"""Mangchi residency agent.

Runs on the Jetson AGX Thor (mangchi) and owns the lifecycle of vLLM processes
on its single Blackwell GPU. Grimoire (on another host) drives it over HTTP to
make remote vLLM models load/unload the way grimoire's local models do.

See DEC-20260909-002. The design is "many registered, few resident": an
unbounded registry of launch specs, and a resident set bounded by the Thor's
unified-memory budget, with LRU eviction and pinning.

The agent is the single authority on what is running on the Thor. It does not
track grimoire's state and grimoire does not track mangchi's memory.

Known limitation: residency is tracked in this process's memory. If shutdown
cannot confirm a model's process group is dead, the reservation is retained for
the running manager but is lost when the agent exits — a fresh agent has no
record of surviving workers. Cross-restart reconciliation (scanning for and
reaping orphaned vLLM processes at startup before admitting models) is a
deliberate follow-up; see DEC-20260909-002.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import signal
import subprocess
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger("mangchi_agent")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

SPECS_PATH = os.environ.get(
    "MANGCHI_AGENT_SPECS", str(Path(__file__).resolve().parents[2] / "etc" / "mangchi-agent.json")
)
# Total unified memory the residency set may use, in GiB. Thor has 128; leave
# headroom for the OS, CUDA runtime, and KV cache growth beyond estimate.
MEMORY_BUDGET_GIB = float(os.environ.get("MANGCHI_AGENT_BUDGET_GIB", "115"))
# Flash-Next's prepared-state path normally initializes in about 3 minutes.
# Retain enough margin for cold-cache variation and source-checkpoint fallback.
HEALTH_TIMEOUT_S = float(os.environ.get("MANGCHI_AGENT_HEALTH_TIMEOUT_S", "900"))
STOP_TIMEOUT_S = float(os.environ.get("MANGCHI_AGENT_STOP_TIMEOUT_S", "60"))
# CUDA allocations on Thor share physical RAM with the host and are not fully
# visible to Docker's memory cgroup. Keep enough host memory available for the
# kernel, agent, and an orderly vLLM shutdown.
HOST_MEMORY_FLOOR_GIB = float(os.environ.get("MANGCHI_AGENT_HOST_MEMORY_FLOOR_GIB", "6"))
HOST_MEMORY_POLL_S = float(os.environ.get("MANGCHI_AGENT_HOST_MEMORY_POLL_S", "0.25"))
STARTUP_ABORT_TIMEOUT_S = int(os.environ.get("MANGCHI_AGENT_STARTUP_ABORT_TIMEOUT_S", "3"))

# Trusted source networks: loopback, the LAN, and the tailnet. The agent exposes
# process lifecycle (load/unload), so it must not answer arbitrary internet
# clients even though it binds all interfaces to serve LAN and tailnet peers.
# Grimoire reaches it through mangchi.tail.lost.plus. Fails closed if the
# env override is empty.
_DEFAULT_TRUSTED = "127.0.0.0/8,10.0.0.0/24,100.64.0.0/10,::1/128"
TRUSTED_NETWORKS = [
    ipaddress.ip_network(x.strip())
    for x in os.environ.get("MANGCHI_AGENT_TRUSTED_CIDRS", _DEFAULT_TRUSTED).split(",")
    if x.strip()
]


def host_available_gib(path: str = "/proc/meminfo") -> float:
    """Read Linux MemAvailable, including reclaimable cache, in GiB."""
    for line in Path(path).read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1024**2)
    raise RuntimeError(f"MemAvailable is missing from {path}")


@dataclass
class LaunchSpec:
    """How to serve one registered model. Adding a model = adding a spec."""

    model_path: str
    resident_gb: float
    gpu_mem_util: Optional[float] = None
    model_path_host: Optional[str] = None  # host path, for docker -v mount
    serve_args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    port: int = 8000
    pinned: bool = False
    vllm_bin: str = "vllm"
    # When vllm_docker_image is set, the model runs as a sibling docker container
    # (the agent itself runs in a container with the docker socket mounted).
    vllm_docker_image: Optional[str] = None
    docker_runtime: str = "nvidia"
    models_dir_container: str = "/models"
    models_dir_host: Optional[str] = None
    cache_dir_container: str = "/root/.cache"
    cache_dir_host: Optional[str] = None
    # Repo chat templates, mounted read-only like Grimoire's /templates.
    templates_dir_container: str = "/templates"
    templates_dir_host: Optional[str] = None


@dataclass
class Resident:
    name: str
    spec: LaunchSpec
    # None for a resident adopted at startup: its launcher belonged to a
    # previous agent process and is already gone.
    process: Optional[subprocess.Popen]
    port: int
    pgid: Optional[int] = None
    container: Optional[str] = None  # set when launched as a docker container
    status: str = "loading"
    started_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    min_host_available_gib: Optional[float] = None


def _pid_of(r: "Resident") -> Optional[int]:
    """Launcher pid, or None for a resident adopted from a previous agent."""
    return r.process.pid if r.process is not None else None


def load_specs(path: str = SPECS_PATH) -> dict[str, LaunchSpec]:
    raw = json.loads(Path(path).read_text())
    specs: dict[str, LaunchSpec] = {}
    for name, cfg in raw.get("models", {}).items():
        specs[name] = LaunchSpec(
            model_path=cfg["model_path"],
            resident_gb=float(cfg["resident_gb"]),
            gpu_mem_util=(float(cfg["gpu_mem_util"]) if "gpu_mem_util" in cfg else None),
            model_path_host=cfg.get("model_path_host"),
            serve_args=list(cfg.get("serve_args", [])),
            env=dict(cfg.get("env", {})),
            port=int(cfg.get("port", 8000)),
            pinned=bool(cfg.get("pinned", False)),
            vllm_bin=cfg.get("vllm_bin", "vllm"),
            vllm_docker_image=cfg.get("vllm_docker_image"),
            docker_runtime=cfg.get("docker_runtime", "nvidia"),
            models_dir_container=cfg.get("models_dir_container", "/models"),
            models_dir_host=cfg.get("models_dir_host"),
            cache_dir_container=cfg.get("cache_dir_container", "/root/.cache"),
            cache_dir_host=cfg.get("cache_dir_host"),
            templates_dir_container=cfg.get("templates_dir_container", "/templates"),
            templates_dir_host=cfg.get("templates_dir_host"),
        )
    return specs


def build_launch_command(name: str, spec: LaunchSpec) -> list[str]:
    """The argv used to start one model's vLLM process (host binary or docker)."""
    serve = ["serve", spec.model_path, "--port", str(spec.port)]
    if spec.gpu_mem_util is not None:
        serve += ["--gpu-memory-utilization", str(spec.gpu_mem_util)]
    serve += list(spec.serve_args)
    if not spec.vllm_docker_image:
        return [spec.vllm_bin, *serve]
    # Sibling-container launch: name it so status/cleanup can find it, map the
    # port, and mount the model dir read-only. --init gives a reaping PID 1.
    cmd = [
        "docker", "run", "-d", "--init",
        "--name", f"mangchi-vllm-{name}",
        "--runtime", spec.docker_runtime,
        "-p", f"{spec.port}:{spec.port}",
    ]
    if spec.models_dir_host:
        cmd += ["-v", f"{spec.models_dir_host}:{spec.models_dir_container}:ro"]
    if spec.cache_dir_host:
        cmd += ["-v", f"{spec.cache_dir_host}:{spec.cache_dir_container}"]
    if spec.templates_dir_host:
        cmd += ["-v", f"{spec.templates_dir_host}:{spec.templates_dir_container}:ro"]
    for k, v in spec.env.items():
        cmd += ["-e", f"{k}={v}"]
    # Name vllm as the entrypoint rather than the first argument: the Thor image
    # has no entrypoint, but spark1's already runs `vllm serve`.
    cmd += ["--entrypoint", "vllm", spec.vllm_docker_image, *serve]
    return cmd


class ResidencyManager:
    """Owns vLLM processes on the Thor. Single-device budget + LRU + pinning."""

    def __init__(
        self,
        specs: dict[str, LaunchSpec],
        budget_gib: float = MEMORY_BUDGET_GIB,
        memory_floor_gib: float = HOST_MEMORY_FLOOR_GIB,
        available_gib: Callable[[], float] = host_available_gib,
    ):
        self.specs = specs
        self.budget_gib = budget_gib
        self.memory_floor_gib = memory_floor_gib
        self._available_gib = available_gib
        self.resident: dict[str, Resident] = {}
        self._lock = asyncio.Lock()
        self._stop_tasks: dict[str, "asyncio.Task"] = {}
        self._load_tasks: dict[str, "asyncio.Task"] = {}
        self._closing = False
        # Set by POST /restart: the next shutdown leaves model containers
        # running for the restarted agent to adopt.
        self.keep_residents = False

    def _used_gib(self) -> float:
        return sum(r.spec.resident_gb for r in self.resident.values())

    def _free_gib(self) -> float:
        return self.budget_gib - self._used_gib()

    def _group_alive(self, r: Resident) -> bool:
        """True if any member of the resident's process group still exists."""
        if r.container:
            return self._container_running(r.container)
        if r.pgid is None:
            return r.process is not None and r.process.poll() is None
        try:
            os.killpg(r.pgid, 0)
            return True
        except ProcessLookupError:
            # No such process/group: confirmed gone.
            return False
        except PermissionError:
            # Group exists but we can't signal it — it is NOT confirmed gone.
            # Treating this as absent would release the reservation over live
            # workers. Surface it as alive so shutdown fails honestly.
            return True

    @staticmethod
    def _docker(args: list[str], merge_stderr: bool = False) -> tuple[int, str]:
        try:
            out = subprocess.run(
                ["docker", *args], capture_output=True, text=True, timeout=30
            )
            text = out.stdout or ""
            if merge_stderr:
                text = text + (out.stderr or "")
            return out.returncode, text.strip()
        except Exception as exc:
            return 1, str(exc)

    def _container_running(self, name: str) -> bool:
        rc, out = self._docker(["inspect", "-f", "{{.State.Running}}", name])
        return rc == 0 and out == "true"

    def _container_exit_detail(self, name: str) -> str:
        """Capture a stopped container's real exit state before cleanup."""
        rc, state = self._docker(
            [
                "inspect",
                "-f",
                "exit={{.State.ExitCode}} oom={{.State.OOMKilled}} error={{json .State.Error}}",
                name,
            ]
        )
        if rc != 0:
            return "container state unavailable"
        # A container's stderr arrives on `docker logs`' stderr, and engine
        # tracebacks go there. Merge both streams or the crash reason is lost.
        logs_rc, logs = self._docker(
            ["logs", "--tail", "400", name], merge_stderr=True
        )
        if logs_rc == 0 and logs:
            logger.error("final logs for failed container %s:\n%s", name, logs)
        return state

    def _stop_container(self, name: str, timeout_s: int) -> None:
        # docker stop sends SIGTERM then SIGKILL after the timeout — graceful
        # first, matching the Thor's SIGKILL-avoidance need.
        self._docker(["stop", "-t", str(timeout_s), name])

    def _remove_container(self, name: str) -> None:
        self._docker(["rm", "-f", name])

    def _signal_group(self, r: Resident, sig: int) -> None:
        # Prefer the pgid captured at launch — reliable even after the launcher
        # has been reaped, and avoids os.getpgid() on a stale/reused PID.
        if r.pgid is not None:
            try:
                os.killpg(r.pgid, sig)
                return
            except (ProcessLookupError, PermissionError):
                pass
        if r.process is None:
            return
        try:
            r.process.send_signal(sig)
        except ProcessLookupError:
            pass

    def _reap_launcher(self, r: Resident) -> None:
        """Reap the launcher so an exited one doesn't linger as a zombie and make
        the group look alive. Non-blocking."""
        if r.process is None:
            return
        try:
            r.process.wait(timeout=0)
        except Exception:
            pass

    async def _wait_group_gone(self, r: Resident, timeout: float) -> bool:
        """Poll until no group member survives (reaping the launcher meanwhile).

        Returns True on confirmed group death, False on timeout. Cannot rely on
        signal-0 alone to distinguish a zombie from a live worker, so the
        launcher is reaped each poll.
        """
        deadline = time.time() + timeout
        while True:
            self._reap_launcher(r)
            if not await asyncio.to_thread(self._group_alive, r):
                return True
            if time.time() >= deadline:
                return False
            await asyncio.sleep(0.5)

    async def _reap_group(self, r: Resident) -> None:
        """Stop the whole process group and confirm it is gone.

        Raises RuntimeError if the group cannot be confirmed dead — the caller
        must NOT release the reservation in that case, or a replacement could be
        admitted over live workers holding CUDA memory.
        """
        if r.container:
            await self._reap_container(r)
            return
        self._signal_group(r, signal.SIGTERM)
        if await self._wait_group_gone(r, STOP_TIMEOUT_S):
            return
        logger.warning("group for %s survived SIGTERM; SIGKILL as last resort", r.name)
        self._signal_group(r, signal.SIGKILL)
        if await self._wait_group_gone(r, 10):
            return
        raise RuntimeError(
            f"process group for '{r.name}' could not be confirmed dead after SIGKILL"
        )

    async def _reap_container(self, r: Resident) -> None:
        """Stop+remove the model's container, confirming it is gone."""
        assert r.container is not None
        name = r.container
        await asyncio.to_thread(self._stop_container, name, int(STOP_TIMEOUT_S))
        deadline = time.time() + STOP_TIMEOUT_S + 15
        while await asyncio.to_thread(self._container_running, name):
            if time.time() >= deadline:
                raise RuntimeError(f"container '{name}' would not stop")
            await asyncio.sleep(0.5)
        await asyncio.to_thread(self._remove_container, name)

    def _ensure_stop_task(self, name: str) -> "asyncio.Task":
        """Return the single in-flight stop task for name, creating it if needed.

        The task OWNS the manager lock and runs the full stop to completion,
        detached from any caller. Callers wait on it via asyncio.shield, so a
        cancelled caller detaches without cancelling the stop.
        """
        task = self._stop_tasks.get(name)
        if task is None or task.done():
            task = asyncio.ensure_future(self._stop_locked(name))
            self._stop_tasks[name] = task
            task.add_done_callback(lambda t, n=name: self._drop_task(self._stop_tasks, n, t))
        return task

    async def _stop_locked(self, name: str) -> bool:
        """Full stop under the manager lock. Runs to completion inside its own
        task regardless of caller cancellation. Raises RuntimeError if the group
        cannot be confirmed dead — the reservation is retained in that case.
        """
        async with self._lock:
            r = self.resident.get(name)
            if not r:
                return False
            logger.info("stopping %s (pid %s, pgid %s)", name, _pid_of(r), r.pgid)
            await self._reap_group(r)  # raises if not confirmed dead
            self.resident.pop(name, None)
            return True

    async def _stop(self, name: str) -> bool:
        """Wait for the model's stop to finish. Caller cancellation only detaches
        the caller (via shield); the stop task itself runs to completion.
        Returns True if a resident was stopped, False if it wasn't resident."""
        task = self._ensure_stop_task(name)
        return await asyncio.shield(task)

    def _plan_evictions(self, need_gib: float, exclude: str) -> list[str]:
        """Compute the LRU victim list to fit need_gib WITHOUT stopping anything.

        Returns the names to evict (oldest-first). Raises 409 if it cannot be
        done — feasibility is decided before any resident is harmed.
        """
        if need_gib > self.budget_gib:
            raise HTTPException(
                status_code=409,
                detail=f"'{exclude}' needs {need_gib:.1f} GiB, above budget {self.budget_gib:.1f} GiB",
            )
        free = self._free_gib()
        if free >= need_gib:
            return []
        candidates = sorted(
            (r for r in self.resident.values() if not r.spec.pinned and r.name != exclude),
            key=lambda r: r.last_used,
        )
        victims: list[str] = []
        for r in candidates:
            if free >= need_gib:
                break
            victims.append(r.name)
            free += r.spec.resident_gb
        if free < need_gib:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"cannot free {need_gib:.1f} GiB for '{exclude}': "
                    "remaining residents are pinned"
                ),
            )
        return victims

    async def _evict_until_fits(self, need_gib: float, exclude: str) -> None:
        """Evict the planned LRU victims to fit need_gib (feasibility pre-checked).

        Runs INLINE — the caller (the load task) already holds the lock, so it
        reaps victims directly rather than going through the detached stop task
        (which would deadlock on the same lock).
        """
        for victim in self._plan_evictions(need_gib, exclude):
            logger.info("evicting LRU resident %s to make room", victim)
            await self._stop_inline(victim)

    async def _stop_inline(self, name: str) -> None:
        """Stop a resident while the caller ALREADY holds the lock. Retains the
        reservation if the group can't be confirmed dead."""
        r = self.resident.get(name)
        if not r:
            return
        logger.info("stopping %s (pid %s, pgid %s)", name, _pid_of(r), r.pgid)
        await self._reap_group(r)  # raises if not confirmed dead
        self.resident.pop(name, None)

    async def _wait_healthy(self, r: Resident) -> None:
        url = f"http://127.0.0.1:{r.port}/health"
        deadline = time.time() + HEALTH_TIMEOUT_S
        next_health_probe = 0.0
        async with httpx.AsyncClient(timeout=1.0) as client:
            while time.time() < deadline:
                try:
                    available = self._available_gib()
                except Exception as exc:
                    raise HTTPException(
                        status_code=503,
                        detail=f"cannot verify host memory safety while loading '{r.name}': {exc}",
                    ) from exc
                if r.min_host_available_gib is None or available < r.min_host_available_gib:
                    r.min_host_available_gib = available
                if available < self.memory_floor_gib:
                    logger.error(
                        "aborting %s startup: host available memory %.2f GiB is below %.2f GiB floor",
                        r.name,
                        available,
                        self.memory_floor_gib,
                    )
                    # Begin shutdown before returning to the generic cleanup
                    # path. Waiting a normal 60 seconds here would let a CUDA
                    # allocation continue pushing the unified-memory host.
                    if r.container:
                        await asyncio.to_thread(
                            self._stop_container,
                            r.container,
                            STARTUP_ABORT_TIMEOUT_S,
                        )
                    else:
                        self._signal_group(r, signal.SIGTERM)
                    raise HTTPException(
                        status_code=507,
                        detail=(
                            f"stopped '{r.name}' during startup: host available memory "
                            f"fell to {available:.2f} GiB (safety floor {self.memory_floor_gib:.2f} GiB)"
                        ),
                    )
                # `docker run -d` exits successfully as soon as it creates the
                # sibling container. For container residents, inspect that
                # container instead of treating the launcher exit as failure.
                now = time.time()
                if now >= next_health_probe:
                    if not await asyncio.to_thread(self._group_alive, r):
                        if r.container:
                            exit_detail = await asyncio.to_thread(
                                self._container_exit_detail, r.container
                            )
                        else:
                            rc = r.process.returncode if r.process is not None else None
                            exit_detail = f"exit={rc}"
                        raise HTTPException(
                            status_code=500,
                            detail=f"vLLM for '{r.name}' exited during startup ({exit_detail})",
                        )
                    try:
                        resp = await client.get(url)
                        if resp.status_code == 200:
                            return
                    except httpx.HTTPError:
                        pass
                    next_health_probe = now + 3
                await asyncio.sleep(HOST_MEMORY_POLL_S)
        raise HTTPException(status_code=504, detail=f"'{r.name}' did not become healthy in {HEALTH_TIMEOUT_S}s")

    async def load(self, name: str, evict: bool = True) -> dict:
        task = self._ensure_load_task(name, evict)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # A cancelled caller must not cancel a shared lifecycle task. A
            # task cancelled by unload, however, is an ordinary API outcome.
            if task.cancelled():
                raise HTTPException(status_code=409, detail=f"load for '{name}' was cancelled")
            raise

    def _ensure_load_task(self, name: str, evict: bool = True) -> "asyncio.Task":
        task = self._load_tasks.get(name)
        if task is None or task.done():
            task = asyncio.ensure_future(self._load_locked(name, evict))
            self._load_tasks[name] = task
            task.add_done_callback(lambda t, n=name: self._drop_task(self._load_tasks, n, t))
        return task

    def _drop_task(self, table: dict, name: str, task: "asyncio.Task") -> None:
        # Remove only if the entry still points at THIS task, and surface any
        # non-cancellation exception so a detached failure isn't silently lost.
        if table.get(name) is task:
            table.pop(name, None)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error("lifecycle task for %s failed: %r", name, exc)

    async def _load_locked(self, name: str, evict: bool = True) -> dict:
        async with self._lock:
            if self._closing:
                raise HTTPException(status_code=503, detail="agent is shutting down")
            if name not in self.specs:
                raise HTTPException(status_code=404, detail=f"unknown model '{name}'")
            if name in self.resident:
                r = self.resident[name]
                if await asyncio.to_thread(self._group_alive, r):
                    r.last_used = time.time()
                    return {"name": name, "status": "already-resident", "port": r.port}
                logger.warning("discarding dead resident %s before reload", name)
                await self._reap_group(r)
                self.resident.pop(name, None)
            spec = self.specs[name]
            if not evict and self._plan_evictions(spec.resident_gb, exclude=name):
                raise HTTPException(
                    status_code=409,
                    detail=f"Loading '{name}' would unload another model; only an administrator can do that",
                )
            await self._evict_until_fits(spec.resident_gb, exclude=name)
            cmd = build_launch_command(name, spec)
            env = {**os.environ, **spec.env}
            logger.info("launching %s: %s", name, " ".join(cmd))
            if spec.vllm_docker_image:
                # Clear any stale container with our name from a prior run, then
                # launch. docker run -d returns immediately; the tracked entity
                # is the named container, not the (already-exited) CLI process.
                await asyncio.to_thread(self._remove_container, f"mangchi-vllm-{name}")
            proc = subprocess.Popen(cmd, env=env, start_new_session=True)
            if spec.vllm_docker_image:
                pgid = None
                container = f"mangchi-vllm-{name}"
                try:
                    rc = await asyncio.to_thread(proc.wait)
                except BaseException:
                    # Unload/shutdown cancelled the load before the resident was
                    # registered: ensure the docker CLI exits and reap any
                    # container it already created before releasing self._lock.
                    def _settle_launcher() -> None:
                        if proc.poll() is None:
                            try:
                                proc.terminate()
                            except OSError:
                                pass
                            try:
                                proc.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                try:
                                    proc.kill()
                                except OSError:
                                    pass
                                proc.wait()

                    await asyncio.to_thread(_settle_launcher)
                    stub = Resident(
                        name=name,
                        spec=spec,
                        process=None,
                        port=spec.port,
                        pgid=None,
                        container=container,
                    )
                    await self._reap_container(stub)
                    raise
                if rc != 0:
                    await asyncio.to_thread(self._remove_container, container)
                    raise HTTPException(
                        status_code=500,
                        detail=f"docker run for '{name}' failed (rc={rc})",
                    )
            else:
                container = None
                try:
                    pgid = os.getpgid(proc.pid)
                except (ProcessLookupError, PermissionError):
                    pgid = None
            r = Resident(name=name, spec=spec, process=proc, port=spec.port, pgid=pgid, container=container)
            self.resident[name] = r
            try:
                await self._wait_healthy(r)
            except BaseException:
                # Startup failed: shut the process group down and WAIT, so the
                # lock isn't released while a live process holds GPU/port. The
                # caller may have been cancelled, but THIS task continues.
                await self._stop_inline(name)
                raise
            r.status = "loaded"
            return {"name": name, "status": "loaded", "port": r.port, "resident_gb": spec.resident_gb}

    async def unload(self, name: str) -> dict:
        # Unload is also the emergency brake for a slow or unsafe startup. Do
        # not queue behind the complete health wait: cancel the owned load task,
        # which performs full inline cleanup before releasing the manager lock.
        cancelled_load = False
        load_task = self._load_tasks.get(name)
        if load_task is not None and not load_task.done():
            cancelled_load = True
            load_task.cancel()
            try:
                await asyncio.shield(load_task)
            except asyncio.CancelledError:
                pass
        try:
            stopped = await self._stop(name)
        except RuntimeError as exc:
            # Group not confirmed dead: reservation retained, report honestly.
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        if not stopped and not cancelled_load:
            return {"name": name, "status": "not-resident"}
        return {"name": name, "status": "unloaded"}

    async def adopt_existing(self) -> None:
        """Re-attach to model containers a previous agent left running.

        A graceful shutdown stops every resident, so this normally finds
        nothing. It matters after POST /restart, which leaves them running on
        purpose, and when the previous agent died without running its
        shutdown (crash, SIGKILL, host power loss): the container keeps holding
        GPU memory that a fresh agent would neither count against the budget nor
        be able to stop, and the next load would collide with it.

        A container that is running but does not answer /health is not useful to
        anyone, so it is stopped rather than adopted.
        """
        for name, spec in self.specs.items():
            container = f"mangchi-vllm-{name}"
            if not await asyncio.to_thread(self._container_running, container):
                continue
            if await self._probe_health(spec.port):
                started_at = await asyncio.to_thread(self._container_started_at, container)
                r = Resident(
                    name=name,
                    spec=spec,
                    process=None,
                    port=spec.port,
                    container=container,
                    status="loaded",
                    started_at=started_at,
                )
                self.resident[name] = r
                logger.info(
                    "adopted running container for '%s' on port %d (%.1f GiB reserved)",
                    name,
                    spec.port,
                    spec.resident_gb,
                )
                continue
            logger.warning(
                "container for '%s' is running but not serving; stopping it", name
            )
            await asyncio.to_thread(self._stop_container, container, int(STOP_TIMEOUT_S))
            await asyncio.to_thread(self._remove_container, container)

    async def _probe_health(self, port: int) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                return (await client.get(f"http://127.0.0.1:{port}/health")).status_code == 200
        except Exception:
            return False

    def _container_started_at(self, name: str) -> float:
        """Container start time, so adopted residents report a true uptime."""
        rc, out = self._docker(["inspect", "-f", "{{.State.StartedAt}}", name])
        if rc != 0 or not out:
            return time.time()
        try:
            return datetime.fromisoformat(out.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return time.time()

    @staticmethod
    def _resident_payload(
        r: Resident,
        *,
        alive: bool,
        pid: Optional[int],
        status: str,
        min_host_available_gib: Optional[float],
    ) -> dict:
        return {
            "name": r.name,
            "port": r.port,
            "pid": pid,
            "alive": alive,
            "status": status,
            "pinned": r.spec.pinned,
            "resident_gb": r.spec.resident_gb,
            "min_host_available_gib": (
                round(min_host_available_gib, 2)
                if min_host_available_gib is not None
                else None
            ),
            "uptime_s": round(time.time() - r.started_at, 1),
            "url": f"http://127.0.0.1:{r.port}/v1",
        }

    def status(self, name: Optional[str] = None) -> dict:
        def one(r: Resident) -> dict:
            return self._resident_payload(
                r,
                alive=self._group_alive(r),
                pid=_pid_of(r),
                status=r.status,
                min_host_available_gib=r.min_host_available_gib,
            )

        if name is not None:
            r = self.resident.get(name)
            if not r:
                return {"name": name, "resident": False, "registered": name in self.specs}
            d = one(r)
            d["resident"] = True
            return d
        return {
            "budget_gib": self.budget_gib,
            "used_gib": round(self._used_gib(), 2),
            "free_gib": round(self._free_gib(), 2),
            "host_available_gib": round(self._available_gib(), 2),
            "host_memory_floor_gib": self.memory_floor_gib,
            "registered": sorted(self.specs.keys()),
            "resident": [one(r) for r in self.resident.values()],
        }

    async def status_async(self, name: Optional[str] = None) -> dict:
        """Snapshot resident state on the event loop, then offload blocking probes."""
        if name is not None:
            r = self.resident.get(name)
            if not r:
                return {"name": name, "resident": False, "registered": name in self.specs}
            pid = _pid_of(r)
            status = r.status
            min_avail = r.min_host_available_gib
            alive = await asyncio.to_thread(self._group_alive, r)
            d = self._resident_payload(
                r,
                alive=alive,
                pid=pid,
                status=status,
                min_host_available_gib=min_avail,
            )
            d["resident"] = True
            return d

        snapshots = [
            (r, _pid_of(r), r.status, r.min_host_available_gib)
            for r in list(self.resident.values())
        ]
        used_gib = sum(r.spec.resident_gb for r, _, _, _ in snapshots)
        free_gib = self.budget_gib - used_gib
        registered = sorted(self.specs.keys())

        def probe() -> tuple[float, list[bool]]:
            return (
                self._available_gib(),
                [self._group_alive(r) for r, _, _, _ in snapshots],
            )

        host_avail, alives = await asyncio.to_thread(probe)
        return {
            "budget_gib": self.budget_gib,
            "used_gib": round(used_gib, 2),
            "free_gib": round(free_gib, 2),
            "host_available_gib": round(host_avail, 2),
            "host_memory_floor_gib": self.memory_floor_gib,
            "registered": registered,
            "resident": [
                self._resident_payload(
                    r,
                    alive=alive,
                    pid=pid,
                    status=status,
                    min_host_available_gib=min_avail,
                )
                for (r, pid, status, min_avail), alive in zip(snapshots, alives)
            ],
        }

    async def shutdown(self) -> None:
        # Stop accepting new loads, let in-flight lifecycle work settle, then
        # stop whatever became resident — so a detached load finishing mid-
        # shutdown isn't left running.
        self._closing = True
        pending = [t for t in list(self._load_tasks.values()) + list(self._stop_tasks.values()) if not t.done()]
        if pending:
            # Shield the drain: cancelling shutdown must not cancel the in-flight
            # lifecycle tasks (bare gather would propagate cancellation to them).
            drain = asyncio.gather(*pending, return_exceptions=True)
            await asyncio.shield(drain)
        if self.keep_residents:
            logger.info("restart: leaving %s running for the next agent", sorted(self.resident) or "nothing")
            return
        for name in list(self.resident.keys()):
            try:
                await self._stop(name)
            except RuntimeError:
                logger.error("shutdown: could not confirm '%s' dead; leaving reservation", name)


def create_app(manager: Optional[ResidencyManager] = None) -> FastAPI:
    mgr = manager or ResidencyManager(load_specs())

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await mgr.adopt_existing()
        yield
        await mgr.shutdown()

    app = FastAPI(title="mangchi-residency-agent", lifespan=lifespan)
    app.state.manager = mgr

    @app.middleware("http")
    async def _trusted_sources_only(request: Request, call_next):
        host = request.client.host if request.client else None
        try:
            addr = ipaddress.ip_address(host) if host else None
        except ValueError:
            addr = None
        allowed = bool(TRUSTED_NETWORKS) and addr is not None and any(
            addr in net for net in TRUSTED_NETWORKS
        )
        if not allowed:
            return JSONResponse(status_code=403, content={"detail": "forbidden source"})
        return await call_next(request)

    @app.post("/restart")
    async def restart():
        """Exit for the container's restart policy, keeping model containers up."""
        mgr.keep_residents = True
        asyncio.get_running_loop().call_later(0.2, os.kill, os.getpid(), signal.SIGTERM)
        return {"status": "restarting", "kept": sorted(mgr.resident)}

    @app.post("/models/{name}/load")
    async def load_model(name: str, evict: bool = True):
        return await mgr.load(name, evict)

    @app.post("/models/{name}/unload")
    async def unload_model(name: str):
        return await mgr.unload(name)

    @app.get("/models/{name}/status")
    async def model_status(name: str):
        return await mgr.status_async(name)

    @app.get("/status")
    async def global_status():
        return await mgr.status_async()

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok"}

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run(
        "grimoire.mangchi_agent:app",
        host=os.environ.get("MANGCHI_AGENT_HOST", "0.0.0.0"),
        port=int(os.environ.get("MANGCHI_AGENT_PORT", "9700")),
        log_level="info",
    )


if __name__ == "__main__":
    main()
