"""Top-level multi-GPU model lifecycle orchestrator (ModelManager)."""

import asyncio
import logging
import os
from collections import OrderedDict

from grimoire import config
from grimoire.proxy.routes_table import publish as default_route_publisher
from grimoire.registry import (
    BACKEND_VLLM_REMOTE,
    is_completion_model,
    registry as default_registry,
)
from grimoire.model_manager.active_model import ActiveModel, LoadRefused
from grimoire.model_manager.allocator import _GpuAllocatorMixin
from grimoire.model_manager.overrides import _RuntimeOverridesMixin
from grimoire.model_manager.placement import RuntimeModelOverride, detect_gpu_count
from grimoire.model_manager.replicas import _ReplicaRoutingMixin

logger = logging.getLogger(__name__)


def _has_usable_fallback(cfg):
    """True when *cfg* defines a fallback whose required API key env var (if any) is set."""
    fallback = (cfg or {}).get("fallback")
    if not isinstance(fallback, dict) or not fallback:
        return False
    env_var = fallback.get("remote-api-key-env") or (cfg or {}).get("remote-api-key-env")
    return not env_var or bool(os.environ.get(env_var))


class ModelManager(_GpuAllocatorMixin, _RuntimeOverridesMixin, _ReplicaRoutingMixin):
    """Manage active models across multiple GPUs.

    GPU allocation priority:
    1. Pinned models use their assigned GPU
    2. Free GPUs are preferred
    3. If no free GPU, evict the oldest-loaded non-pinned model
    """

    def __init__(
        self,
        gpu_count: int | None = 2,
        *,
        registry=None,
        active_model_factory=None,
        route_publisher=None,
    ):
        self.active = {}
        self._gpu_count = gpu_count
        self._registry = registry if registry is not None else default_registry
        self._active_model_factory = active_model_factory or ActiveModel
        self._route_publisher = route_publisher or default_route_publisher
        self._lock = asyncio.Lock()
        self.preset_lock = None
        self.preset_allows_manual_control = False
        self.gpu_mask = None  # set[int] or None (None = all GPUs available)
        self._runtime_overrides: dict[str, RuntimeModelOverride] = {}
        self._pending_overrides: dict[str, RuntimeModelOverride] = {}
        # Mirror mode (set by a preset): each loaded model gets a twin on the other GPU.
        self.mirror = False
        # (model, conversation) -> replica that holds the conversation's KV cache.
        self._replica_affinity: OrderedDict[tuple[str, str], str] = OrderedDict()

    @property
    def gpu_count(self):
        if self._gpu_count is None:
            self._gpu_count = detect_gpu_count()
        return self._gpu_count

    @gpu_count.setter
    def gpu_count(self, value):
        self._gpu_count = value

    def _new_active_model(self, name, cfg, port, gpu):
        if self._active_model_factory is ActiveModel:
            return ActiveModel(name, cfg, port, gpu, registry=self._registry)
        return self._active_model_factory(name, cfg, port, gpu)

    async def prepare_preset_activation(self, name, *, manual_control, gpu_mask, mirror=False):
        async with self._lock:
            cleared = []
            if not manual_control:
                cleared = sorted(self._runtime_overrides)
                self._runtime_overrides.clear()
            self.preset_lock = name
            self.preset_allows_manual_control = manual_control
            self.gpu_mask = set(gpu_mask) if gpu_mask is not None else None
            self.mirror = mirror
            if not mirror:
                for twin_name, twin in list(self.active.items()):
                    if getattr(twin, "twin_of", None) is not None:
                        await self._stop_active_model(twin_name, twin)
            active = self.list_active()
        return active, cleared

    @staticmethod
    def _startup_timeout(cfg):
        startup_timeout = cfg.get("startup-timeout", config.DEFAULT_STARTUP_TIMEOUT)
        try:
            return float(startup_timeout)
        except (TypeError, ValueError):
            return float(config.DEFAULT_STARTUP_TIMEOUT)

    async def _start_active_model(self, active: ActiveModel):
        """Start an ActiveModel and wait until it is ready."""
        active.status = config.MODEL_STATUS_LOADING
        await asyncio.to_thread(active.start)
        await active.wait_ready(timeout=self._startup_timeout(active.cfg))
        active.status = config.MODEL_STATUS_LOADED

    async def _stop_active_model(self, name: str, active: ActiveModel, drop_on_success: bool = True):
        """Stop a tracked model, but retain failed cleanup in manager state."""
        # Keep ownership while making the backend unavailable to clients.
        active._unloading = True
        active._unload_token = object()
        active.status = config.MODEL_STATUS_UNLOADED
        self._publish_routes()
        try:
            await asyncio.to_thread(active.stop)
        except Exception as e:
            active.status = config.MODEL_STATUS_FAILED
            self.active[name] = active
            raise RuntimeError(f"failed to stop {name}: {e}") from e
        finally:
            active._unloading = False
            self._publish_routes()
        if drop_on_success and self.active.get(name) is active:
            self.active.pop(name, None)
        await self._stop_twin(name)

    async def _restore_incumbents(self, incumbents):
        """Best-effort restart of incumbents evicted during failed replacement startup."""
        errors = []
        for name, incumbent in incumbents:
            try:
                await self._start_active_model(incumbent)
            except Exception as e:
                incumbent.status = config.MODEL_STATUS_FAILED
                try:
                    await self._stop_active_model(name, incumbent)
                    errors.append(f"{name}: {e}")
                except Exception as stop_error:
                    errors.append(f"{name}: {e}; {stop_error}")
        return errors

    async def _start_model_locked(self, model_name, *, evict=True):
        """Locked lifecycle body shared by ordinary starts and runtime reconfiguration.

        evict=False refuses a start that would stop another model to make room.
        """
        existing_direct = self.active.get(model_name)
        if existing_direct is not None:
            if (existing_direct.status == config.MODEL_STATUS_LOADED
                    and existing_direct.is_running()):
                return existing_direct
            await self._stop_active_model(model_name, existing_direct)

        cfg = self.effective_config(model_name)
        if not cfg:
            raise KeyError(f"Model '{model_name}' not found in registry")
        _, existing = self._compatible_active_entry(model_name, cfg, ready_only=True)
        if existing is not None:
            return existing
        valid, reason = self._registry.validate(model_name, gpu_count=self.gpu_count)
        if not valid:
            raise RuntimeError(reason)
        self._validate_effective_config(model_name, cfg)

        if cfg.get("backend") == BACKEND_VLLM_REMOTE:
            active = self._new_active_model(model_name, cfg, port=None, gpu=None)
            active.allow_evict = evict
            self.active[model_name] = active
            try:
                await self._start_active_model(active)
            except Exception:
                active.status = config.MODEL_STATUS_FAILED
                try:
                    await self._stop_active_model(model_name, active)
                except Exception:
                    pass
                raise
            logger.info("Started %s on remote backend %s", model_name, active.backend_base_url)
            self._publish_routes()
            return active

        if cfg.get("cpu-only"):
            port = self._find_cpu_port()
            active = self._new_active_model(model_name, cfg, port, gpu=None)
            self.active[model_name] = active
            await self._start_active_model(active)
            self._publish_routes()
            return active

        budget = self._model_budget_mib(cfg)
        placement, incumbents = await self._allocate_gpu(model_name, cfg)
        if incumbents and not evict:
            names = ", ".join(name for name, _ in incumbents)
            raise LoadRefused(
                f"Loading '{model_name}' would unload {names}; only an administrator can do that"
            )
        gpu = placement.primary
        ignored_ports = {incumbent.port for _, incumbent in incumbents if incumbent.port is not None}
        port = self._find_available_port_excluding(gpu, ignored_ports)
        active = self._new_active_model(model_name, cfg, port, placement)
        stopped_incumbents = []
        try:
            for name, incumbent in incumbents:
                logger.info("Evicting %s from GPU placement %s for replacement model %s",
                            name, getattr(incumbent, "gpus", [incumbent.gpu]), model_name)
                await asyncio.to_thread(incumbent.stop)
                stopped_incumbents.append((name, incumbent))
            if budget is not None and incumbents:
                await asyncio.sleep(0.5)
                free = await asyncio.to_thread(self._get_gpu_free_vram_mib, gpu)
                if free is None:
                    logger.warning("Post-eviction VRAM query failed on GPU %s; proceeding optimistically for %s", gpu, model_name)
                elif free < budget:
                    raise RuntimeError(
                        f"Post-eviction VRAM check failed on GPU {gpu}: free={free} MiB, budget={budget} MiB"
                    )
            self.active[model_name] = active
            await self._start_active_model(active)
        except Exception as exc:
            active.status = config.MODEL_STATUS_FAILED
            try:
                await self._stop_active_model(model_name, active)
            except Exception as stop_error:
                raise RuntimeError(f"{exc}; {stop_error}") from exc
            rollback_errors = await self._restore_incumbents(stopped_incumbents)
            if rollback_errors:
                raise RuntimeError(f"{exc}; rollback failed for evicted incumbents: {'; '.join(rollback_errors)}") from exc
            raise
        for name, incumbent in stopped_incumbents:
            if self.active.get(name) is incumbent:
                self.active.pop(name, None)
            await self._stop_twin(name)
        logger.info("Started %s on GPU placement %s, port %s", model_name, active.gpus, port)
        self._publish_routes()
        return active

    def _preset_blocks(self, cfg, preset_bypass):
        """Presets govern Grimoire's own GPUs. A remote model's host runs its own
        residency agent, so a preset never locks starting or stopping it."""
        if self.preset_lock is None or preset_bypass or self.preset_allows_manual_control:
            return False
        return (cfg or {}).get("backend") != BACKEND_VLLM_REMOTE

    async def start_model(self, model_name, _preset_bypass=False, *, evict=True):
        """Start a model with GPU allocation priority: pinned, free, oldest eviction."""
        resolved_name = self._registry.resolve(model_name)
        if not resolved_name:
            raise KeyError(f"Model '{model_name}' not found in registry")
        model_name = resolved_name
        cfg = self.effective_config(model_name)
        if not cfg:
            raise KeyError(f"Model '{model_name}' not found in registry")

        # Ready models serve proxied traffic without taking the global lock.
        # A live process may still be loading: those callers wait for the
        # lifecycle lock and recheck after the existing startup finishes.
        direct = self.active.get(model_name)
        if direct is None or direct.is_running():
            _, existing = self._compatible_active_entry(model_name, cfg, ready_only=True)
            if existing is not None:
                return existing

        async with self._lock:
            # Re-read under the lock: a registry edit while waiting must not keep
            # a remote exemption for what _start_model_locked launches locally.
            if self._preset_blocks(self.effective_config(model_name), _preset_bypass):
                raise RuntimeError(
                    f"Preset '{self.preset_lock}' is active. "
                    f"Deactivate the preset before manually starting models."
                )
            active = await self._start_model_locked(model_name, evict=evict)
            if self.mirror and active.name == model_name:
                await self._start_twin_locked(model_name, active, evict=evict)
            return active

    def get_status(self, model_name):
        """Return router-mode status for a registry entry."""
        model_name = self._registry.resolve(model_name) or model_name
        _, active = self._compatible_active_entry(model_name)
        if not active:
            return config.MODEL_STATUS_UNLOADED
        return active.status

    async def refresh_remote_statuses(self):
        """Refresh remote models without replacing ambiguous status."""
        reg = self._registry
        candidates = []
        for name in reg.list_all():
            cfg = reg.get(name) or {}
            if cfg.get("backend") != BACKEND_VLLM_REMOTE:
                continue
            active = self.active.get(name)
            if active is not None and active._unloading:
                continue
            if (
                active is not None
                and active.status == config.MODEL_STATUS_LOADING
                and not active.remote_running
            ):
                continue
            active = active or self._new_active_model(name, cfg, port=None, gpu=None)
            candidates.append((name, active, active._unload_token))
        if not candidates:
            return {}

        results = await asyncio.gather(
            *(active.probe_remote_health() for _, active, _ in candidates),
            return_exceptions=True,
        )
        refreshed = {}
        changed = False
        for (name, active, unload_token), result in zip(candidates, results):
            # Discard probes that overlap cleanup, even if it has finished.
            if active._unloading or active._unload_token is not unload_token:
                continue
            if isinstance(result, BaseException) or result is None:
                continue
            current = self.active.get(name)
            if current is not None and current is not active:
                continue
            status = (
                config.MODEL_STATUS_LOADING
                if result == config.MODEL_STATUS_LOADING
                else config.MODEL_STATUS_LOADED
                if result
                else config.MODEL_STATUS_UNLOADED
            )
            refreshed[name] = status
            if current is None and status != config.MODEL_STATUS_UNLOADED:
                self.active[name] = active
                current = active
                changed = True
            if current is None:
                continue
            remote_running = status != config.MODEL_STATUS_UNLOADED
            if current.remote_running != remote_running or current.status != status:
                current.remote_running = remote_running
                current.status = status
                changed = True
        if changed:
            self._publish_routes()
        return refreshed

    async def stop_model(self, model_name, _preset_bypass=False):
        """Stop an active model."""
        model_name = self._registry.resolve(model_name) or model_name
        async with self._lock:
            active_name, active = self._compatible_active_entry(model_name)
            if self.preset_lock is not None and self._preset_blocks(
                active.cfg if active else self.effective_config(model_name), _preset_bypass
            ):
                raise RuntimeError(
                    f"Preset '{self.preset_lock}' is active. "
                    f"Deactivate the preset before manually stopping models."
                )
            if not active or active_name is None:
                return False
            await self._stop_active_model(active_name, active)
            logger.info(f"Stopped {active_name}")
            return True

    def get_active(self, model_name):
        """Get active model info."""
        model_name = self._registry.resolve(model_name) or model_name
        _, active = self._compatible_active_entry(model_name)
        return active

    def list_active(self):
        """List all running active models."""
        return [
            name for name, active in self.active.items()
            if active.is_running() and getattr(active, "twin_of", None) is None
        ]

    def resolve_default_model(self, *, exclude=None, include_loading=False):
        """Return the online completion model to serve requests for 'default'.

        Prefers the registry's configured default target when it is currently
        online (or has a configured fallback backend); otherwise selects
        automatically among online completion models (preferring non-api-only
        models, then most recently started).
        """
        reg = self._registry
        excluded = set(exclude or ())

        def _eligible(statuses):
            candidates = []
            for name, active in self.active.items():
                if name in excluded or getattr(active, "twin_of", None) is not None:
                    continue
                if active.status not in statuses or not active.is_running():
                    continue
                if getattr(active, "hosted_remote", False):
                    continue
                cfg = reg.get(name) or getattr(active, "cfg", None)
                if not is_completion_model(cfg):
                    continue
                candidates.append((name, active, cfg))
            return candidates

        candidates = _eligible({config.MODEL_STATUS_LOADED})
        if not candidates and include_loading:
            candidates = _eligible({config.MODEL_STATUS_LOADING})

        get_default = getattr(reg, "get_default_target", None)
        preferred = get_default() if callable(get_default) else None
        if preferred:
            preferred = reg.resolve(preferred) or preferred
            for name, _, _ in candidates:
                if name == preferred:
                    return name
            if preferred not in excluded:
                preferred_cfg = reg.get(preferred)
                if is_completion_model(preferred_cfg) and _has_usable_fallback(preferred_cfg):
                    return preferred

        if not candidates:
            return None

        def _sort_key(item):
            name, active, cfg = item
            started = getattr(active, "started", None)
            ts = started.timestamp() if started is not None else 0.0
            return (bool(cfg.get("api-only", False)), -ts, name)

        candidates.sort(key=_sort_key)
        return candidates[0][0]

    async def shutdown(self, keep_remote=False):
        """Gracefully stop all active models.

        keep_remote leaves models on other machines loaded (a restart, not a
        shutdown); the next request for one finds it already resident.
        """
        async with self._lock:
            for name, active in list(self.active.items()):
                if keep_remote and active.cfg.get("backend") == BACKEND_VLLM_REMOTE:
                    logger.info(f"Restart: leaving remote {name} loaded")
                    continue
                logger.info(f"Shutting down {name}")
                await asyncio.to_thread(active.stop)
            self.active.clear()
            self._runtime_overrides.clear()
            self._pending_overrides.clear()
            self._publish_routes()
