"""Mangchi residency agent logic: budget, LRU eviction, pinning, unknown models.

These tests stub out subprocess launch and health polling so no real vLLM,
process, or network is needed. They pin the residency rules from
DEC-20260909-002: registered-vs-resident, memory budget, LRU eviction, pinning.
"""

import asyncio
import pytest

from grimoire import mangchi_agent as agent
from grimoire.mangchi_agent import LaunchSpec, ResidencyManager
from fastapi import HTTPException


def run(coro):
    return asyncio.run(coro)


class FakeProc:
    _next_pid = 1000

    def __init__(self, *a, **k):
        FakeProc._next_pid += 1
        self.pid = FakeProc._next_pid
        self.returncode = None
        self._signals = []

    def poll(self):
        return self.returncode

    def send_signal(self, sig):
        self._signals.append(sig)
        self.returncode = 0

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        if timeout is not None and self.returncode is None:
            import subprocess as _sp
            raise _sp.TimeoutExpired(cmd="fake", timeout=timeout)
        return self.returncode


def _specs():
    return {
        "small": LaunchSpec(model_path="/m/small", resident_gb=30, port=8001),
        "large": LaunchSpec(model_path="/m/large", resident_gb=80, port=8002),
        "pinned": LaunchSpec(model_path="/m/pinned", resident_gb=40, port=8003, pinned=True),
    }


@pytest.fixture
def mgr(monkeypatch):
    monkeypatch.setattr(agent.subprocess, "Popen", FakeProc)
    # Neutralize every OS process/signal boundary so FakeProc's invented PIDs
    # can never reach a real process or process group. Individual tests can
    # re-stub these to observe calls.
    monkeypatch.setattr(agent.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(agent.os, "killpg", lambda pgid, sig: None)
    m = ResidencyManager(_specs(), budget_gib=110, available_gib=lambda: 1000)

    async def _no_healthy(r):
        return None

    monkeypatch.setattr(m, "_wait_healthy", _no_healthy)
    # Group reaping must not actually block on fake processes.
    monkeypatch.setattr(m, "_group_alive", lambda r: False)
    return m


def test_load_within_budget(mgr):
    out = run(mgr.load("small"))
    assert out["status"] == "loaded"
    st = mgr.status()
    assert st["used_gib"] == 30
    assert "small" in [r["name"] for r in st["resident"]]


def test_reload_is_idempotent(mgr, monkeypatch):
    run(mgr.load("small"))
    monkeypatch.setattr(mgr, "_group_alive", lambda _resident: True)
    out = run(mgr.load("small"))
    assert out["status"] == "already-resident"
    assert len(mgr.resident) == 1


def test_reload_discards_dead_resident(mgr, monkeypatch):
    run(mgr.load("small"))
    old_resident = mgr.resident["small"]
    reaped = []

    async def _reap(resident):
        reaped.append(resident)

    monkeypatch.setattr(mgr, "_group_alive", lambda _resident: False)
    monkeypatch.setattr(mgr, "_reap_group", _reap)
    out = run(mgr.load("small"))

    assert out["status"] == "loaded"
    assert reaped == [old_resident]
    assert mgr.resident["small"] is not old_resident


def test_lru_eviction_succeeds_when_it_frees_enough(mgr):
    # small + another unpinned small-ish resident; evicting one frees enough.
    mgr.specs["small2"] = LaunchSpec(model_path="/m/small2", resident_gb=30, port=8004)
    mgr.budget_gib = 100
    run(mgr.load("small"))    # 30 used, 70 free
    run(mgr.load("small2"))   # 60 used, 40 free
    # large needs 80; only 40 free. Evicting both small residents frees 60,
    # leaving large (80) as the sole resident within the 100 budget.
    mgr.resident["small"].last_used -= 100   # small is oldest
    mgr.resident["small2"].last_used -= 10
    out = run(mgr.load("large"))
    assert out["status"] == "loaded"
    names = set(mgr.resident.keys())
    assert "small" not in names
    assert "small2" not in names
    assert "large" in names
    assert mgr.status()["used_gib"] == 80


def test_load_without_eviction_refuses_instead_of_evicting(mgr):
    mgr.budget_gib = 100
    run(mgr.load("small"))   # 30 used, 70 free; large needs 80
    with pytest.raises(HTTPException) as e:
        run(mgr.load("large", evict=False))
    assert e.value.status_code == 409
    assert "only an administrator" in e.value.detail
    assert set(mgr.resident) == {"small"}


def test_status_reports_loading_until_health_check_completes(mgr, monkeypatch):
    async def scenario():
        started = asyncio.Event()
        release = asyncio.Event()

        async def wait_healthy(_resident):
            started.set()
            await release.wait()

        monkeypatch.setattr(mgr, "_wait_healthy", wait_healthy)
        load_task = asyncio.create_task(mgr.load("small"))
        await started.wait()
        assert mgr.status("small")["status"] == "loading"
        release.set()
        await load_task
        assert mgr.status("small")["status"] == "loaded"

    run(scenario())


def test_docker_launch_command_shape():
    name = "thor-model"
    spec = agent.LaunchSpec(
        model_path="/models/thor-model",
        resident_gb=40,
        gpu_mem_util=0.5,
        port=8002,
        serve_args=["--chat-template", "/templates/chat.jinja"],
        vllm_docker_image="mangchi-vllm:test",
        models_dir_host="/home/yeowool/models",
        cache_dir_host="/home/yeowool/.cache/mangchi-vllm",
        templates_dir_host="/home/yeowool/inference/templates",
    )
    cmd = agent.build_launch_command(name, spec)
    assert cmd[0] == "docker" and "run" in cmd and "-d" in cmd
    assert f"mangchi-vllm-{name}" in cmd
    assert "--runtime" in cmd and "nvidia" in cmd
    # port published, model dir mounted ro, image + vllm serve present
    joined = " ".join(cmd)
    assert "-p 8002:8002" in joined
    assert "/home/yeowool/models:/models:ro" in joined
    assert "/home/yeowool/.cache/mangchi-vllm:/root/.cache" in joined
    assert "--entrypoint vllm mangchi-vllm:test serve /models/thor-model" in joined
    assert "/home/yeowool/inference/templates:/templates:ro" in joined
    assert "--chat-template /templates/chat.jinja" in joined
    assert "--gpu-memory-utilization 0.5" in joined


def test_container_resident_alive_and_reap(mgr, monkeypatch):
    # A container-backed resident is tracked by docker state, not host pgid.
    mgr.specs["cont"] = LaunchSpec(
        model_path="/models/x", resident_gb=10, port=9001,
        vllm_docker_image="img", models_dir_host="/host/models",
    )
    states = {"running": True}
    removed = []
    monkeypatch.setattr(mgr, "_container_running", lambda c: states["running"])
    monkeypatch.setattr(mgr, "_stop_container", lambda c, t: states.__setitem__("running", False))
    monkeypatch.setattr(mgr, "_remove_container", lambda c: removed.append(c))
    # docker run -d exits 0 immediately on success
    monkeypatch.setattr(agent.subprocess, "Popen", lambda *a, **k: type("P", (), {"wait": lambda s: 0, "pid": 1})())
    run(mgr.load("cont"))
    r = mgr.resident["cont"]
    assert r.container == "mangchi-vllm-cont"
    out = run(mgr.unload("cont"))
    assert out["status"] == "unloaded"
    assert "mangchi-vllm-cont" in removed


def test_infeasible_load_does_not_harm_residents(mgr):
    # 40 pinned + 30 unpinned under 110 budget; 80 cannot fit even after evicting
    # the unpinned resident, so the request must 409 WITHOUT touching anyone.
    run(mgr.load("small"))    # 30 unpinned
    run(mgr.load("pinned"))   # 40 pinned
    mgr.resident["small"].last_used -= 100
    with pytest.raises(HTTPException) as e:
        run(mgr.load("large"))
    assert e.value.status_code == 409
    # pre-check must have rejected before evicting: both residents intact.
    assert "small" in mgr.resident
    assert "pinned" in mgr.resident


def test_oversized_spec_rejected_before_eviction(mgr):
    mgr.specs["huge"] = LaunchSpec(model_path="/m/huge", resident_gb=200, port=8009)
    run(mgr.load("small"))
    with pytest.raises(HTTPException) as e:
        run(mgr.load("huge"))
    assert e.value.status_code == 409
    assert "small" in mgr.resident  # not evicted by an impossible request


def test_failed_start_cleans_up_and_waits(mgr, monkeypatch):
    # Health check raises: the failed process must be stopped (and waited on)
    # and removed from residency, not abandoned holding memory/port.
    async def _boom(r):
        raise RuntimeError("never healthy")

    monkeypatch.setattr(mgr, "_wait_healthy", _boom)
    with pytest.raises(RuntimeError):
        run(mgr.load("small"))
    assert "small" not in mgr.resident
    assert mgr.status()["used_gib"] == 0


def test_stop_signals_process_group(mgr, monkeypatch):
    run(mgr.load("small"))
    r = mgr.resident["small"]
    calls = []
    monkeypatch.setattr(agent.os, "killpg", lambda pgid, sig: calls.append((pgid, sig)))
    run(mgr.unload("small"))
    # SIGTERM (15) must go to the captured process group, not only the PID.
    assert (r.pgid, 15) in calls


def test_cleanup_waits_for_slow_group(mgr, monkeypatch):
    # A group that stays alive for a few polls must delay _stop until it's gone;
    # this proves cleanup actually waits (a non-waiting _stop would pass earlier
    # tests but fail here).
    run(mgr.load("small"))
    r = mgr.resident["small"]
    polls = {"n": 0}

    def _alive(res):
        polls["n"] += 1
        return polls["n"] <= 3  # alive for first 3 checks, then gone

    monkeypatch.setattr(mgr, "_group_alive", _alive)
    monkeypatch.setattr(agent.asyncio, "sleep", _instant_sleep)
    run(mgr.unload("small"))
    assert polls["n"] > 3  # reaped only after the group stopped reporting alive
    assert "small" not in mgr.resident


async def _instant_sleep(_):
    return None


def test_unload_cancels_inflight_load(mgr, monkeypatch):
    # An unload request is the recovery path for a long startup. It must cancel
    # and clean up immediately rather than wait for health or its timeout.
    started = agent.asyncio.Event()

    async def _slow_healthy(r):
        started.set()
        await agent.asyncio.Event().wait()

    async def _scenario():
        monkeypatch.setattr(mgr, "_wait_healthy", _slow_healthy)
        load_task = agent.asyncio.ensure_future(mgr.load("small"))
        await started.wait()
        unloaded = await mgr.unload("small")
        with pytest.raises(HTTPException) as exc:
            await load_task
        return exc.value, unloaded

    load_error, unloaded = run(_scenario())
    assert load_error.status_code == 409
    assert unloaded["status"] == "unloaded"
    assert "small" not in mgr.resident


def test_memory_floor_aborts_startup_and_cleans_up(mgr, monkeypatch):
    readings = iter([1000, 11])
    mgr.memory_floor_gib = 12
    mgr._available_gib = lambda: next(readings, 11)
    monkeypatch.setattr(
        mgr,
        "_wait_healthy",
        agent.ResidencyManager._wait_healthy.__get__(mgr),
    )
    monkeypatch.setattr(mgr, "_group_alive", lambda _resident: True)

    async def _reap(_resident):
        return None

    monkeypatch.setattr(mgr, "_reap_group", _reap)
    monkeypatch.setattr(agent.asyncio, "sleep", _instant_sleep)

    class UnhealthyClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, _url):
            raise agent.httpx.ConnectError("not ready")

    monkeypatch.setattr(agent.httpx, "AsyncClient", lambda **_kwargs: UnhealthyClient())
    with pytest.raises(HTTPException) as exc:
        run(mgr.load("small"))
    assert exc.value.status_code == 507
    assert "safety floor" in exc.value.detail
    assert "small" not in mgr.resident
    assert mgr.status()["used_gib"] == 0


def test_unconfirmed_group_death_retains_reservation(mgr, monkeypatch):
    # If the group never reports gone, unload must NOT claim success or release
    # the reservation — a replacement must not be admitted over live workers.
    run(mgr.load("small"))
    monkeypatch.setattr(mgr, "_group_alive", lambda r: True)  # never dies
    monkeypatch.setattr(agent.asyncio, "sleep", _instant_sleep)
    # Drive the poll loop to timeout instantly by advancing time.
    clock = {"t": 0.0}
    monkeypatch.setattr(agent.time, "time", lambda: clock["t"])

    async def _advance(_):
        clock["t"] += 1000  # jump past every deadline on each poll

    monkeypatch.setattr(agent.asyncio, "sleep", _advance)
    with pytest.raises(HTTPException) as e:
        run(mgr.unload("small"))
    assert e.value.status_code == 500
    assert "small" in mgr.resident          # reservation retained
    assert mgr.status()["used_gib"] == 30   # accounting NOT dropped


def test_zombie_launcher_does_not_block_reap(mgr, monkeypatch):
    # An exited-but-unreaped launcher is a zombie in the group; reaping it during
    # the wait lets group polling see the group as gone without SIGKILL timeout.
    # The group's disappearance is made to DEPEND on the launcher having been
    # reaped — so if reaping is removed, the group never "dies" and this fails.
    run(mgr.load("small"))
    r = mgr.resident["small"]
    state = {"launcher_reaped": False}
    r.process.returncode = 0  # launcher has exited (but stays a zombie until reaped)

    def _reap(res):
        state["launcher_reaped"] = True

    def _alive(res):
        # group looks alive until the launcher zombie is reaped
        return not state["launcher_reaped"]

    kills = []
    monkeypatch.setattr(mgr, "_reap_launcher", _reap)
    monkeypatch.setattr(mgr, "_group_alive", _alive)
    monkeypatch.setattr(mgr, "_signal_group", lambda res, sig: kills.append(sig))
    monkeypatch.setattr(agent.asyncio, "sleep", _instant_sleep)
    out = run(mgr.unload("small"))
    assert out["status"] == "unloaded"
    assert "small" not in mgr.resident
    assert state["launcher_reaped"] is True
    assert 9 not in kills  # SIGKILL was not needed once the zombie was reaped


def test_adopt_existing_reattaches_to_a_healthy_container(mgr, monkeypatch):
    """A crashed agent leaves containers running; a fresh one must reclaim them.

    Graceful shutdown stops every resident, so this path only matters after a
    crash, SIGKILL, or power loss. Without it the container keeps holding GPU
    memory the new agent neither counts nor can stop.
    """
    monkeypatch.setattr(mgr, "_container_running", lambda c: c == "mangchi-vllm-large")
    monkeypatch.setattr(mgr, "_container_started_at", lambda c: 1000.0)

    async def healthy(port):
        return True

    monkeypatch.setattr(mgr, "_probe_health", healthy)

    run(mgr.adopt_existing())

    assert "large" in mgr.resident
    adopted = mgr.resident["large"]
    assert adopted.status == "loaded"
    assert adopted.container == "mangchi-vllm-large"
    assert adopted.process is None  # its launcher belonged to the dead agent
    assert adopted.started_at == 1000.0
    # The reservation must count against the budget, or the next load oversubscribes.
    assert mgr.status()["used_gib"] == 80
    assert mgr.status()["resident"][0]["pid"] is None


def test_adopt_existing_stops_a_container_that_is_not_serving(mgr, monkeypatch):
    stopped = []
    monkeypatch.setattr(mgr, "_container_running", lambda c: c == "mangchi-vllm-large")
    monkeypatch.setattr(mgr, "_stop_container", lambda c, t: stopped.append(c))
    monkeypatch.setattr(mgr, "_remove_container", lambda c: None)

    async def unhealthy(port):
        return False

    monkeypatch.setattr(mgr, "_probe_health", unhealthy)

    run(mgr.adopt_existing())

    assert mgr.resident == {}
    assert stopped == ["mangchi-vllm-large"]


def test_shutdown_stops_residents_unless_keep_residents_set(mgr, monkeypatch):
    run(mgr.load("small"))
    stopped = []

    async def _stop(name):
        stopped.append(name)
        mgr.resident.pop(name, None)
        return True

    monkeypatch.setattr(mgr, "_stop", _stop)
    mgr.keep_residents = True
    run(mgr.shutdown())
    assert stopped == [] and "small" in mgr.resident

    mgr.keep_residents = False
    run(mgr.shutdown())
    assert stopped == ["small"]
