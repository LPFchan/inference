"""Ephemeral runtime placement/pin overrides and manual clone/pin controls."""

import asyncio
import copy
import math
import sys

from grimoire.registry import BACKEND_VLLM_REMOTE
from grimoire.model_manager.placement import (
    GpuPlacement,
    RuntimeModelOverride,
    _PIN_INHERIT,
    _PIN_UNPINNED,
    effective_extra_args,
    validate_multi_gpu_selectors,
)


def _registry():
    return sys.modules[__package__].registry


class _RuntimeOverridesMixin:
    """Runtime placement/pin overlays and manual reconfiguration controls."""

    def _override(self, model_name, *, include_pending=True):
        if include_pending and model_name in self._pending_overrides:
            return self._pending_overrides[model_name]
        return self._runtime_overrides.get(model_name, RuntimeModelOverride())

    def runtime_override_names(self):
        return sorted(self._runtime_overrides)

    def effective_config(self, model_name, *, include_pending=True):
        cfg = copy.deepcopy(_registry().get(model_name) or {})
        override = self._override(model_name, include_pending=include_pending)
        if override.gpu_ids is not None:
            cfg["gpu-ids"] = list(override.gpu_ids)
            if override.tensor_split is not None:
                cfg["extra-args"] = list(cfg.get("extra-args", []) or []) + [
                    "--tensor-split", ",".join(str(value) for value in override.tensor_split)
                ]
        return cfg

    def effective_fixed_gpu(self, model_name, *, include_pending=True):
        state = self._override(model_name, include_pending=include_pending).pin_state
        if isinstance(state, int):
            return state
        if state == _PIN_UNPINNED:
            return None
        return _registry().get_fixed_gpu(model_name)

    def is_effectively_fixed(self, model_name):
        state = self._override(model_name).pin_state
        if isinstance(state, int):
            return True
        if state == _PIN_UNPINNED:
            return False
        return _registry().is_fixed(model_name)

    def override_metadata(self, model_name):
        reg = _registry()
        override = self._override(model_name, include_pending=False)
        cfg = self.effective_config(model_name, include_pending=False)
        active = self.get_active(model_name)
        requested = cfg.get("gpu-ids")
        pin = self.effective_fixed_gpu(model_name, include_pending=False)
        if requested is None and pin is not None:
            requested = [pin]
        if cfg.get("backend") == BACKEND_VLLM_REMOTE:
            placement_source = "remote"
        elif override.gpu_ids is not None:
            placement_source = "runtime"
        elif cfg.get("gpu-ids") is not None:
            placement_source = "registry"
        elif isinstance(override.pin_state, int):
            placement_source = "runtime"
        elif override.pin_state == _PIN_UNPINNED:
            placement_source = "dynamic"
        elif reg.get_fixed_gpu(model_name) is not None:
            placement_source = "registry"
        else:
            placement_source = "dynamic"
        return {
            "gpu": active.gpu if active else None,
            "gpus": list(active.gpus) if active else [],
            "requested_gpu": requested[0] if requested else None,
            "requested_gpus": list(requested or []),
            "placement_source": placement_source,
            "pinned": pin is not None,
            "pinned_gpu": pin,
            "pin_source": (
                "runtime" if override.pin_state != _PIN_INHERIT
                else ("registry" if reg.get_fixed_gpu(model_name) is not None else None)
            ),
            "runtime_override": {
                "gpu_ids": list(override.gpu_ids) if override.gpu_ids is not None else None,
                "tensor_split": list(override.tensor_split) if override.tensor_split is not None else None,
                "pin": override.pin_state,
            } if not override.empty else None,
        }

    def _validate_effective_config(self, model_name, cfg):
        gpu_ids = cfg.get("gpu-ids")
        if gpu_ids is None:
            return
        placement = GpuPlacement(tuple(gpu_ids))
        if len(gpu_ids) < 2:
            raise ValueError("gpu_ids must contain at least two GPU IDs")
        if any(gpu >= self.gpu_count for gpu in gpu_ids):
            raise ValueError(f"gpu_ids contains a GPU outside range 0-{self.gpu_count - 1}")
        incompatible = []
        for field in ("cpu-only", "vram-budget-mib"):
            if cfg.get(field):
                incompatible.append(field)
        if incompatible:
            raise ValueError(f"gpu_ids is incompatible with {', '.join(incompatible)}")
        pin = self.effective_fixed_gpu(model_name)
        if pin is not None and pin != placement.primary:
            raise ValueError(f"Pinned GPU {pin} must equal primary gpu_ids[0] ({placement.primary})")
        validate_multi_gpu_selectors(cfg, placement)

    def _require_manual_control(self):
        if self.preset_lock is not None and not self.preset_allows_manual_control:
            raise RuntimeError(
                f"Preset '{self.preset_lock}' is active. Deactivate the preset before changing runtime controls."
            )

    @staticmethod
    def _has_tensor_split_selector(cfg):
        args = effective_extra_args(cfg)
        for token in args:
            if token.partition("=")[0] in {"--tensor-split", "-ts"}:
                return True
        return False

    async def _replace_override_locked(self, model_name, override, *, reload_active, load_unloaded):
        previous = self._runtime_overrides.get(model_name)
        # Placement overrides belong to one registry entry. A compatible
        # reasoning alias may share its process for inference, but changing this
        # alias must never stop or re-key the sibling that owns that process.
        active = self.active.get(model_name)
        self._pending_overrides[model_name] = override

        def commit_override():
            self._pending_overrides.pop(model_name, None)
            if override.empty:
                self._runtime_overrides.pop(model_name, None)
            else:
                self._runtime_overrides[model_name] = override

        try:
            cfg = self.effective_config(model_name)
            self._validate_effective_config(model_name, cfg)
            if active is None:
                result = await self._start_model_locked(model_name) if load_unloaded else None
                commit_override()
                return result
            if not reload_active:
                commit_override()
                return active
            self.active.pop(model_name, None)
            await asyncio.to_thread(active.stop)
            try:
                result = await self._start_model_locked(model_name)
                commit_override()
                return result
            except Exception as replacement_error:
                self._pending_overrides.pop(model_name, None)
                self.active[model_name] = active
                try:
                    await self._start_active_model(active)
                except Exception as rollback_error:
                    raise RuntimeError(
                        f"{replacement_error}; rollback failed for {model_name}: {rollback_error}"
                    ) from replacement_error
                self._publish_routes()
                raise
        except Exception:
            self._pending_overrides.pop(model_name, None)
            if previous is None:
                self._runtime_overrides.pop(model_name, None)
            else:
                self._runtime_overrides[model_name] = previous
            if active is not None and self.active.get(model_name) is None:
                self.active[model_name] = active
            raise

    async def clone_model(self, model_name, gpu_ids, tensor_split=None):
        reg = _registry()
        model_name = reg.resolve(model_name) or model_name
        if not reg.get(model_name):
            raise KeyError(f"Model '{model_name}' not found in registry")
        placement = GpuPlacement(tuple(gpu_ids))
        if not placement.is_multi:
            raise ValueError("gpu_ids must contain at least two GPU IDs")
        if tensor_split is not None:
            if not isinstance(tensor_split, (list, tuple)) or any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                for value in tensor_split
            ):
                raise ValueError("tensor_split must contain only numeric values")
            split = tuple(float(value) for value in tensor_split)
        else:
            split = None
        if split is not None:
            if len(split) != len(placement.device_ids):
                raise ValueError("tensor_split must have one value per gpu_ids member")
            if any(not math.isfinite(value) or value < 0 for value in split) or not any(split):
                raise ValueError("tensor_split values must be finite non-negative numbers with a positive total")
            if self._has_tensor_split_selector(reg.get(model_name) or {}):
                raise ValueError("tensor_split conflicts with an existing model or family tensor-split selector")
        async with self._lock:
            self._require_manual_control()
            if any(not self._is_gpu_allowed(gpu) for gpu in placement.device_ids):
                raise RuntimeError("gpu_ids contains a GPU excluded by active GPU mask")
            old = self._override(model_name)
            override = RuntimeModelOverride(placement.device_ids, split, old.pin_state)
            same = override == old
            active = await self._replace_override_locked(
                model_name, override, reload_active=not same, load_unloaded=True,
            )
        return active, self.override_metadata(model_name)

    async def declone_model(self, model_name):
        reg = _registry()
        model_name = reg.resolve(model_name) or model_name
        if not reg.get(model_name):
            raise KeyError(f"Model '{model_name}' not found in registry")
        async with self._lock:
            self._require_manual_control()
            old = self._override(model_name)
            if old.gpu_ids is None:
                return self.get_active(model_name), self.override_metadata(model_name)
            override = RuntimeModelOverride(pin_state=old.pin_state)
            active = await self._replace_override_locked(model_name, override, reload_active=True, load_unloaded=False)
        return active, self.override_metadata(model_name)

    async def pin_model(self, model_name, gpu):
        reg = _registry()
        model_name = reg.resolve(model_name) or model_name
        if not reg.get(model_name):
            raise KeyError(f"Model '{model_name}' not found in registry")
        if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0 or gpu >= self.gpu_count:
            raise ValueError(f"gpu must be an integer in range 0-{self.gpu_count - 1}")
        async with self._lock:
            self._require_manual_control()
            if not self._is_gpu_allowed(gpu):
                raise RuntimeError(f"GPU {gpu} is excluded by active GPU mask")
            old = self._override(model_name)
            if old.gpu_ids is not None and gpu != old.gpu_ids[0]:
                raise ValueError(f"gpu must equal the sharded placement primary GPU {old.gpu_ids[0]}")
            override = RuntimeModelOverride(old.gpu_ids, old.tensor_split, gpu)
            active = self.active.get(model_name)
            reload_active = active is not None and (active.gpu != gpu)
            active = await self._replace_override_locked(
                model_name, override, reload_active=reload_active, load_unloaded=False,
            )
        return active, self.override_metadata(model_name)

    async def unpin_model(self, model_name):
        reg = _registry()
        model_name = reg.resolve(model_name) or model_name
        if not reg.get(model_name):
            raise KeyError(f"Model '{model_name}' not found in registry")
        async with self._lock:
            self._require_manual_control()
            old = self._override(model_name)
            override = RuntimeModelOverride(old.gpu_ids, old.tensor_split, _PIN_UNPINNED)
            active = await self._replace_override_locked(model_name, override, reload_active=False, load_unloaded=False)
        return active, self.override_metadata(model_name)
