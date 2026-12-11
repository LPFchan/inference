"""Alias process sharing, replica routing/affinity, route publishing, and mirror twins."""

import asyncio
import hashlib
import logging
import sys

from grimoire import config
from grimoire.chat_template import (
    REQUEST_ONLY_TEMPLATE_KWARGS,
    configured_chat_template_kwargs,
)
from grimoire.registry import BACKEND_VLLM_REMOTE
from grimoire.model_manager.placement import (
    GpuPlacement,
    mirror_twin_name,
    runtime_command_signature,
)

logger = logging.getLogger(__name__)


def _pkg():
    return sys.modules[__package__]


class _ReplicaRoutingMixin:
    """Replica selection, route table publication, alias reuse, and mirror twins."""

    REPLICA_AFFINITY_CAP = 4096

    def _compatible_active_entry(self, model_name, cfg=None, *, ready_only=False):
        """Find shared ownership; startup reuse additionally requires readiness."""
        direct = self.active.get(model_name)
        if (direct is not None
                and (not ready_only or direct.status == config.MODEL_STATUS_LOADED)
                and (direct.is_running() or direct.status == config.MODEL_STATUS_FAILED)):
            return model_name, direct

        cfg = cfg or self.effective_config(model_name)
        if not cfg:
            return None, None
        if cfg.get("gpu-ids") is not None:
            return None, None
        get_family_defaults = getattr(_pkg().registry, "get_family_defaults", lambda _family: {})
        family_defaults = get_family_defaults(cfg.get("family"))
        requested_template_kwargs = configured_chat_template_kwargs(cfg, family_defaults)
        signature = runtime_command_signature(cfg)
        if signature is None:
            return None, None
        for active_name, active in self.active.items():
            if getattr(active, "twin_of", None) is not None:
                continue
            if ready_only and active.status != config.MODEL_STATUS_LOADED:
                continue
            if not active.is_running() and active.status != config.MODEL_STATUS_FAILED:
                continue
            active_cfg = active.cfg
            if active_cfg.get("gpu-ids") is not None:
                continue
            active_family_defaults = get_family_defaults(active_cfg.get("family"))
            active_template_kwargs = configured_chat_template_kwargs(
                active_cfg, active_family_defaults
            )
            if not any(
                key in requested_template_kwargs or key in active_template_kwargs
                for key in REQUEST_ONLY_TEMPLATE_KWARGS
            ):
                continue
            if (cfg.get("replica_peers") or []) != (active_cfg.get("replica_peers") or []):
                continue
            requested_gpu = self.effective_fixed_gpu(model_name)
            active_gpu = self.effective_fixed_gpu(active_name)
            if requested_gpu != active_gpu:
                continue
            if runtime_command_signature(active_cfg) == signature:
                return active_name, active
        return None, None

    def pick_replica(self, model_name, conversation_key=None, caller_key=None):
        """Pick which copy of a mirrored model serves one chat request.

        A model has copies on other GPUs when mirror mode started a twin for it,
        or when its registry entry lists `replica_peers`. Only loaded copies are
        candidates, so an unmirrored model is served by itself as before. A conversation
        stays on the copy that already holds its KV cache. Anything else goes to
        the copy with the fewest requests in flight; ties go to a copy chosen by
        hashing the caller, so one client's back-to-back requests keep landing
        where their prompt is already cached.
        """
        peers = list((_pkg().registry.get(model_name) or {}).get("replica_peers") or [])
        if mirror_twin_name(model_name) in self.active:
            peers.append(mirror_twin_name(model_name))
        if not peers:
            return model_name
        ready = [
            name for name in dict.fromkeys([model_name, *peers])
            if (active := self.active.get(name)) is not None
            and active.status == config.MODEL_STATUS_LOADED and active.is_running()
        ]
        if not ready:
            return model_name

        affinity = (model_name, conversation_key) if conversation_key else None
        if affinity is not None:
            held = self._replica_affinity.get(affinity)
            if held in ready:
                self._replica_affinity.move_to_end(affinity)
                return held

        tie_key = conversation_key or caller_key or ""
        start = int(hashlib.sha256(tie_key.encode()).hexdigest(), 16) % len(ready)
        order = ready[start:] + ready[:start]
        choice = min(order, key=lambda name: getattr(self.active[name], "inflight", 0))

        if affinity is not None:
            self._replica_affinity[affinity] = choice
            self._replica_affinity.move_to_end(affinity)
            while len(self._replica_affinity) > self.REPLICA_AFFINITY_CAP:
                self._replica_affinity.popitem(last=False)
        return choice

    async def start_replica(self, model_name, replica=None, *, evict=True):
        """Return the loaded copy `pick_replica` chose, or start the model itself.

        A mirror twin is not in the registry, so it is looked up here rather
        than started by name. If the chosen copy stopped since it was picked,
        the request goes to the model as usual.
        """
        if replica and replica != model_name:
            active = self.active.get(replica)
            if (active is not None and active.status == config.MODEL_STATUS_LOADED
                    and active.is_running()):
                return active
        return await self.start_model(model_name, evict=evict)

    def _build_route_table(self):
        """Map each ready model -> its replica backends for the proxy workers.

        A model's replicas are itself plus any ready `replica_peers` (sibling
        data-parallel copies on other GPUs), so the proxy can round-robin a single
        model name across GPUs.
        """
        running = {
            name: a for name, a in self.active.items()
            if a.status == config.MODEL_STATUS_LOADED and a.is_running()
        }

        def entry(name):
            a = running[name]
            return {
                "port": a.port,
                "base_url": a.backend_base_url,
                "backend_model_id": a.cfg.get("alias") or a.backend_model_id or name,
            }

        reg = _pkg().registry
        models = {}
        for name in running:
            if getattr(running[name], "twin_of", None) is not None:
                continue
            replicas = [entry(name)]
            peers = list((reg.get(name) or {}).get("replica_peers", []) or [])
            peers.append(mirror_twin_name(name))
            for peer in peers:
                if peer != name and peer in running:
                    replicas.append(entry(peer))
            models[name] = {"status": "loaded", "replicas": replicas}
        return models

    def _publish_routes(self):
        """Publish the current route table for the stateless proxy workers."""
        try:
            _pkg()._publish_route_table(self._build_route_table())
        except Exception as e:
            logger.warning(f"route table publish failed: {e}")

    async def _stop_twin(self, model_name):
        """Stop the mirror-mode twin of a model that stopped or was evicted."""
        twin = self.active.get(mirror_twin_name(model_name))
        if twin is not None:
            await self._stop_active_model(mirror_twin_name(model_name), twin)

    async def _start_twin_locked(self, model_name, primary, *, evict=True):
        """In mirror mode, start a copy of a just-loaded model on another GPU.

        Only a local model on one GPU gets a twin. A budgeted model gets one
        only where it fits without evicting anything, so a small encoder never
        pushes a chat model's twin out. A failed twin is logged and skipped; the
        model keeps serving from its one copy.
        """
        cfg = primary.cfg
        if (not self.mirror or primary.twin_of is not None
                or cfg.get("backend") == BACKEND_VLLM_REMOTE or cfg.get("cpu-only")
                or cfg.get("gpu-ids") is not None or len(primary.gpus) != 1):
            return None
        twin_name = mirror_twin_name(model_name)
        existing = self.active.get(twin_name)
        if existing is not None and existing.is_running():
            return existing
        others = [gpu for gpu in self._allowed_gpus() if gpu not in primary.gpus]
        if not others:
            return None
        gpu = others[0]
        try:
            budget = self._model_budget_mib(cfg)
            if budget is not None:
                free = await asyncio.to_thread(self._get_gpu_free_vram_mib, gpu)
                if free is None or free < budget:
                    logger.info("Mirror: no room for %s on GPU %s; serving one copy", model_name, gpu)
                    return None
                placement, incumbents = GpuPlacement((gpu,)), []
            else:
                placement, incumbents = self._allocate_exclusive(gpu)
            if incumbents and not evict:
                logger.info("Mirror: twin of %s would unload %s; serving one copy",
                            model_name, ", ".join(name for name, _ in incumbents))
                return None
            for name, incumbent in incumbents:
                logger.info("Mirror: evicting %s from GPU %s for the twin of %s", name, gpu, model_name)
                await self._stop_active_model(name, incumbent)
            twin = _pkg().ActiveModel(twin_name, cfg, self._find_available_port(gpu), placement)
            twin.twin_of = model_name
            self.active[twin_name] = twin
            try:
                await self._start_active_model(twin)
            except Exception:
                twin.status = config.MODEL_STATUS_FAILED
                await self._stop_active_model(twin_name, twin)
                raise
        except Exception as exc:
            logger.warning("Mirror: twin of %s did not start (%s); serving one copy", model_name, exc)
            return None
        logger.info("Mirror: started twin of %s on GPU %s, port %s", model_name, gpu, twin.port)
        self._publish_routes()
        return twin

    def mirror_gpu(self, model_name):
        """GPU of the model's mirror-mode twin, or None."""
        twin = self.active.get(mirror_twin_name(model_name))
        return twin.gpu if twin is not None and twin.is_running() else None
