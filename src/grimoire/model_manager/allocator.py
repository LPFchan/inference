"""GPU placement allocation (explicit, exclusive, VRAM-budgeted) and port selection."""

import asyncio
import subprocess

from grimoire.model_manager.placement import GpuPlacement


class _GpuAllocatorMixin:
    """GPU and local port allocation logic for ModelManager."""

    CPU_PORT_BASE = 8500

    def _is_gpu_allowed(self, gpu_id):
        return self.gpu_mask is None or gpu_id in self.gpu_mask

    def _allowed_gpus(self):
        if self.gpu_mask is not None:
            return sorted(self.gpu_mask)
        return list(range(self.gpu_count))

    def _incumbents_on(self, gpu):
        """All active models currently placed on a GPU."""
        return [
            (name, active)
            for name, active in self.active.items()
            if active.is_running() and gpu in getattr(active, "gpus", [active.gpu])
        ]

    def _allocate_explicit(self, model_name, cfg):
        """Reserve every member of an explicit multi-GPU placement."""
        placement = GpuPlacement(tuple(cfg["gpu-ids"]))
        for gpu in placement.device_ids:
            if gpu >= self.gpu_count:
                raise RuntimeError(f"GPU {gpu} is outside available range")
            if not self._is_gpu_allowed(gpu):
                raise RuntimeError(f"GPU {gpu} is excluded by active GPU mask")

        victims = []
        seen = set()
        for gpu in placement.device_ids:
            for name, active in self._incumbents_on(gpu):
                identity = id(active)
                if identity in seen:
                    continue
                seen.add(identity)
                if self.is_effectively_fixed(name):
                    raise RuntimeError(
                        f"Cannot evict pinned model '{name}' from GPU placement {list(placement.device_ids)}"
                    )
                victims.append((name, active))
        return placement, victims

    def _is_budgeted_incumbent(self, active):
        """A budgeted incumbent declared a footprint and shares spare VRAM; an
        unbudgeted incumbent owns its GPU exclusively."""
        return self._model_budget_mib(active.cfg) is not None

    @staticmethod
    def _model_budget_mib(cfg):
        """Return declared `vram-budget-mib`, or None for unbudgeted (exclusive) models.

        Budgeted models may co-locate on a GPU as long as free VRAM covers the
        budget; unbudgeted models keep the strict one-model-per-GPU behavior.
        """
        budget = cfg.get("vram-budget-mib")
        if isinstance(budget, int) and not isinstance(budget, bool) and budget > 0:
            return budget
        return None

    def _get_gpu_free_vram_mib(self, gpu_id):
        """Query nvidia-smi for free VRAM (MiB) on a GPU. Returns None on failure."""
        try:
            result = subprocess.run(
                ["nvidia-smi", f"--id={gpu_id}",
                 "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0:
                return int(result.stdout.strip())
        except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
            pass
        return None

    def _allocate_exclusive(self, pinned_gpu):
        """Allocation for an unbudgeted (exclusive) model.

        An exclusive model owns its GPU only with respect to other exclusive
        models; budgeted incumbents (e.g. the always-on small models) declared a
        footprint and are treated as non-blocking co-tenants. An exclusive model
        therefore co-locates on top of budgeted incumbents without evicting them,
        and never queries nvidia-smi (it declares no budget of its own).

        Returns (gpu_id, [(name, ActiveModel), ...] incumbents_to_evict).
        """
        if pinned_gpu is not None:
            evict = []
            for name, active in self._incumbents_on(pinned_gpu):
                if self._is_budgeted_incumbent(active):
                    continue  # budgeted co-tenant shares the GPU; never evicted here
                if self.is_effectively_fixed(name):
                    raise RuntimeError(f"Cannot evict pinned model '{name}' from GPU {pinned_gpu}")
                evict.append((name, active))
            return GpuPlacement((pinned_gpu,)), evict

        # Unpinned tiering, safest-for-an-undeclared-footprint first:
        #   1. a truly-empty GPU;
        #   2. evict the oldest non-pinned exclusive incumbent and take its GPU
        #      wholesale — preserves exclusive-swap semantics so loading a second
        #      large chat model swaps it in rather than cramming it onto a small
        #      model's GPU and OOMing;
        #   3. co-locate on a GPU hosting only budgeted co-tenants — a genuine
        #      last resort, used only when there is no exclusive to evict.
        # Budgeted incumbents are never evicted by an exclusive model.
        empty, budgeted_only = [], []
        for gpu in self._allowed_gpus():
            incumbents = self._incumbents_on(gpu)
            if not incumbents:
                empty.append(gpu)
            elif all(self._is_budgeted_incumbent(a) for _, a in incumbents):
                budgeted_only.append(gpu)
        if empty:
            return GpuPlacement((empty[0],)), []

        victim = None
        for name, active in self.active.items():
            allowed_members = [
                gpu for gpu in getattr(active, "gpus", [active.gpu])
                if self._is_gpu_allowed(gpu)
            ]
            if not allowed_members:
                continue
            if self._is_budgeted_incumbent(active) or self.is_effectively_fixed(name):
                continue
            if victim is None or active.started < victim[1].started:
                victim = (name, active, allowed_members[0])
        if victim is not None:
            return GpuPlacement((victim[2],)), [(victim[0], victim[1])]

        if budgeted_only:
            return GpuPlacement((budgeted_only[0],)), []
        raise RuntimeError("All GPUs occupied by pinned or budgeted models")

    async def _allocate_budgeted(self, pinned_gpu, budget):
        """VRAM-budget allocation (budgeted/colocatable models).

        Returns (gpu_id, incumbents_to_evict). Prefers a GPU where the model fits
        without disturbing anyone; only if none exists does it evict non-pinned
        incumbents (pinned incumbents are never evicted). A post-eviction VRAM
        re-check in start_model guards against eviction not freeing enough.
        """
        candidates = [pinned_gpu] if pinned_gpu is not None else self._allowed_gpus()
        if not candidates:
            raise RuntimeError("No GPUs available for allocation")

        last_error = None
        # Pass 1: co-locate without eviction if free VRAM already covers the budget.
        for gpu in candidates:
            sharded_incumbents = [
                name
                for name, active in self._incumbents_on(gpu)
                if len(getattr(active, "gpus", [active.gpu])) > 1
            ]
            if sharded_incumbents:
                last_error = f"GPU {gpu} is exclusively occupied by sharded model(s): {', '.join(sharded_incumbents)}"
                continue
            free = await asyncio.to_thread(self._get_gpu_free_vram_mib, gpu)
            if free is None:
                last_error = f"nvidia-smi query failed for GPU {gpu}"
                continue
            if free >= budget:
                return GpuPlacement((gpu,)), []
            last_error = f"GPU {gpu} free VRAM {free} MiB < budget {budget} MiB"

        # Pass 2: make room by evicting non-pinned incumbents (oldest first).
        # v1 evicts ALL non-pinned incumbents on the chosen GPU rather than the
        # minimum needed — the manager doesn't track per-model VRAM, so it relies
        # on the post-eviction free-VRAM re-check in start_model to confirm fit.
        for gpu in candidates:
            evictable = sorted(
                ((n, a) for n, a in self.active.items()
                 if gpu in getattr(a, "gpus", [a.gpu]) and not self.is_effectively_fixed(n)),
                key=lambda item: item[1].started,
            )
            if evictable:
                return GpuPlacement((gpu,)), evictable

        raise RuntimeError(last_error or "No suitable GPU found")

    async def _allocate_gpu(self, model_name, cfg):
        """Allocate an ordered placement and return incumbents to evict."""
        pinned_gpu = self.effective_fixed_gpu(model_name)
        if pinned_gpu is not None and pinned_gpu >= self.gpu_count:
            raise RuntimeError(f"Pinned GPU {pinned_gpu} is outside available range")
        if pinned_gpu is not None and not self._is_gpu_allowed(pinned_gpu):
            raise RuntimeError(f"Pinned GPU {pinned_gpu} is excluded by active GPU mask")

        if cfg.get("gpu-ids") is not None:
            return self._allocate_explicit(model_name, cfg)

        budget = self._model_budget_mib(cfg)
        if budget is None:
            return self._allocate_exclusive(pinned_gpu)
        return await self._allocate_budgeted(pinned_gpu, budget)

    def _find_available_port(self, gpu_id):
        """Find an available port for a model on a given GPU."""
        return self._find_available_port_excluding(gpu_id)

    def _find_available_port_excluding(self, gpu_id, ignore_ports=None):
        """Find an available port for a model on a given GPU, excluding known victims."""
        ignored = {port for port in (ignore_ports or set()) if port is not None}
        port = 8001 + gpu_id * 10
        for _ in range(100):
            if port in ignored:
                return port
            if not any(m.port == port for m in self.active.values() if m.port not in ignored):
                return port
            port += 1
        raise RuntimeError("No available ports found")

    def _find_cpu_port(self):
        used = {m.port for m in self.active.values() if m.is_running()}
        port = self.CPU_PORT_BASE
        while port in used:
            port += 1
        return port
