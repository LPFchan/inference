#!/usr/bin/python3
"""Idle-only, coordinated replacement of two compatible TensorFold images on the Sparks."""
import argparse
import contextlib
import fcntl
import os
from pathlib import Path
import re
import secrets
import select
import shlex
import subprocess
import tempfile
import time

import handoff
import reload
import standby
from reload import UNIT, WORKER, both, channels, healthy, idle, require

ROOT = Path.home() / "dsv41-1214/mia"
ENV = ROOT / "keys/keys.env"
STAMP = Path.home() / ".local/state/dsv41-1214-keys/prepared"
RUNTIME = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
MARKER = RUNTIME / "dsv41-1214-weight-transfer"
STAGE = RUNTIME / "dsv41-1214-stage"
SYSTEM = ["systemctl", "--user"]
TAG = r"tensorfold-dsv41:[a-zA-Z0-9._-]+"


def run(cmd, timeout=15):
    return subprocess.check_output(cmd, timeout=timeout, text=True, stdin=subprocess.DEVNULL).strip()


def field(key):
    return run(SYSTEM + ["show", UNIT, "-p", key, "--value"])


def configuration(old, new):
    """Use the recipe's fingerprint on both ranks. Only IMAGE and image= may change."""
    env, stamp = ENV.read_text(), STAMP.read_text()
    require(env.splitlines().count("IMAGE=" + old) == 1, "unexpected image in keys.env")
    ids = run(["bash", "-ceu", """
        cd "$1/recipe"
        set -a; source ../keys/keys.env; set +a
        source scripts/config.sh; source scripts/nodes.sh
        [[ "$IMAGE" == "$2" && "$PREPARED_MARKER" == "$4" ]]
        [[ "$(prepared_state)" == "$(cat "$PREPARED_MARKER")" ]]
        for tag in "$2" "$3"; do
            ident=$(image_ident "$tag")
            [[ "$ident" != missing && "$ident" == "$(worker_image_ident 1 "$tag")" ]]
            echo "$ident"
        done
    """, "compare-images", str(ROOT), old, new, str(STAMP)]).splitlines()
    require(len(ids) == 2 and ids[0] != ids[1] and all(re.fullmatch("[a-f0-9]{64}", i) for i in ids),
            "invalid image identities")
    require(stamp.split().count("image=" + ids[0]) == 1, "unexpected prepared stamp")
    candidate = re.sub("^IMAGE=" + re.escape(old) + "$", "IMAGE=" + new, env, flags=re.M)
    return (env, stamp), (candidate, stamp.replace("image=" + ids[0], "image=" + ids[1]))


def write(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        try:
            os.fchmod(f.fileno(), path.stat().st_mode & 0o777)
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def install(before, after):
    require((ENV.read_text(), STAMP.read_text()) == before, "configuration changed")
    write(ENV, after[0])
    try:
        write(STAMP, after[1])
    except BaseException:
        write(ENV, before[0])
        raise


def stop(worker=WORKER):
    run(SYSTEM + ["stop", UNIT], timeout=135)
    require(not run(["ss", "-H", "-lnt", "sport = :8891"]), "port still in use")
    for host in ([], worker):
        names = run(host + ["docker", "ps", "-a", "--filter", "name=" + reload.CONTAINER, "--format", "{{.Names}}"])
        require(reload.CONTAINER not in names.split(),
                "old rank still present")
    if field("ActiveState") == "failed":
        run(SYSTEM + ["reset-failed", UNIT])
    require(field("ActiveState") == "inactive", "unexpected service state")


def confirm(holders, lines):
    until = time.monotonic() + (75 if lines[0].startswith("sent ") else 20)
    for holder, line in zip(holders, lines, strict=True):
        require(select.select([holder.stdout], [], [], max(0, until - time.monotonic()))[0], "relay timeout")
        require(holder.stdout.readline(160).decode().strip() == line, "relay failed at " + line)


@contextlib.contextmanager
def relays(old, new, ticket, fast=False):
    with contextlib.ExitStack() as stack:
        holders = []
        for i, host in enumerate(([], WORKER)):
            cmd = ["python3", "-I", "-u", "-c", Path(handoff.__file__).read_text(), old, new, str(i), ticket,
                   "standby" if fast else "normal"]
            proc = subprocess.Popen(host + [shlex.join(cmd)] if host else cmd, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, bufsize=0)
            stack.callback(release, proc)
            holders.append(proc)
        confirm(holders, ["ready"] * 2)
        yield holders


def release(proc):
    proc.stdin.close()
    try:
        proc.wait(timeout=12)
    except subprocess.TimeoutExpired:
        proc.terminate()
        proc.wait(timeout=5)
    proc.stdout.close()


def export(procs, holders, ticket):
    check = both(procs, "prepare", ticket)
    layouts = [x["layout"] for x in check]
    require(all(x["pid"] and x["layout"] and x["armed"] for x in check), "owner unavailable")
    held = both(procs, "export", ticket)
    require(check == held, "concurrent rank change")
    confirm(holders, ["held " + layout for layout in layouts])
    return layouts


def wait_ready(invocation, limit):
    until = time.monotonic() + limit
    next_check = 0
    while time.monotonic() < until:
        try:
            if healthy():
                return
        except OSError:
            pass
        if time.monotonic() >= next_check:
            require(field("InvocationID") == invocation and field("ActiveState") == "active", "launch failed")
            next_check = time.monotonic() + .5
        time.sleep(.025 if limit <= 100 else .2)
    raise TimeoutError("service did not become healthy")


def swap(invocation, old, new, public, check, fast=False):
    begin = time.monotonic()
    with standby.connection(STAGE) if fast else contextlib.nullcontext(WORKER) as worker:
        perform(invocation, old, new, public, check, fast, worker, begin)
    print(f"command including checks {time.monotonic()-begin:.3f}s")


def perform(invocation, old, new, public, check, fast, worker, begin):
    reload.verify(invocation, old, public)
    before, after = configuration(old, new)
    require(not MARKER.exists(), "transfer already pending")
    vision = standby.encoder(ROOT, new) if fast else ""
    ticket = secrets.token_hex(16)
    issued = time.monotonic()
    changed = False
    started = None
    offline = None
    try:
        with contextlib.ExitStack() as stack:
            if fast:
                stack.callback(standby.discard, worker, ticket)
            holders = stack.enter_context(relays(old, new, ticket, fast))
            with channels() as procs:
                try:
                    layouts = export(procs, holders, ticket)
                    print("both allocations retained", *layouts, flush=True)
                    if fast:
                        standby.stage(ROOT, new, ticket)
                        confirm(holders, ["staged " + layout for layout in layouts])
                        require(standby.encoder(ROOT, new) == vision, "encoder changed during staging")
                        print("both wrappers waiting, vision retained", vision, flush=True)
                    if public:
                        time.sleep(2)
                    reload.verify(invocation, old, public)
                    if fast:
                        standby.confirm_waiting(worker, ticket, new, holders)
                    if check:
                        return
                finally:
                    # Keep serving until the last idle and invocation check.
                    both(procs, "cancel", ticket)
            require((ENV.read_text(), STAMP.read_text()) == before and not MARKER.exists(),
                    "configuration changed during staging")
            require(field("InvocationID") == invocation and field("ActiveState") == "active", "service changed")
            if fast:
                standby.reserve(STAGE, invocation, vision)
            idle(healthy())
            offline = time.monotonic()
            stop(worker)
            stopped = time.monotonic()
            install(before, after)
            changed = True
            with MARKER.open("x") as f:
                os.fchmod(f.fileno(), 0o600)
                f.write(f"{ticket} {new} {int(time.time()) + 60} {vision}\n")
            run(SYSTEM + ["start", UNIT], timeout=60)
            started = field("InvocationID")
            print("new invocation", started, flush=True)
            if fast:
                require(re.fullmatch("[0-9a-f]{32}", started) and started != invocation
                        and field("NRestarts") == "0" and field("ActiveState") == "active",
                        "unexpected launch identity")
                standby.release(STAGE, started, ticket, holders)
            confirm(holders, ["sent " + layout for layout in layouts])
            sent = time.monotonic()
            wait_ready(started, 100)
            ready = time.monotonic()
    except BaseException:
        if offline is not None:
            if MARKER.exists() and MARKER.read_text().startswith(ticket + " "):
                MARKER.unlink()
            # Never stop an unknown invocation or interrupt a newly healthy listener.
            if changed:
                if field("ActiveState") != "inactive":
                    require(field("InvocationID") in ("", started), "different invocation, inspecting manually")
                    require(not run(["ss", "-H", "-lnt", "sport = :8891"]), "listener up, inspecting manually")
                    stop()
                install(after, before)
            if field("ActiveState") == "inactive" and (ENV.read_text(), STAMP.read_text()) == before:
                print("cold rollback to", old, flush=True)
                run(SYSTEM + ["start", UNIT], timeout=60)
                wait_ready(field("InvocationID"), 420)
        raise
    if fast:
        require(standby.encoder(ROOT, new) == vision, "vision was replaced")
    print(f"stop {stopped-offline:.3f}s, start to handoff {sent-stopped:.3f}s, "
          f"handoff to health {ready-sent:.3f}s")
    require(field("InvocationID") == started and field("NRestarts") == "0", "unexpected restart")
    with channels() as procs:
        status = both(procs, "status", "-")
        require([x["layout"] for x in status] == layouts and all(x["generation"] == 1 for x in status),
                "layout or generation changed")
    for host in ([], WORKER):
        log = subprocess.check_output(host + ["docker", "logs", "--tail", "500", reload.CONTAINER],
                                      stderr=subprocess.STDOUT, text=True, timeout=10)
        require("dsv41 resident: reused" in log and '"event": "imported"' in log, "missing reuse evidence")
    print(f"both ranks reused their weights, stop-to-health {ready-offline:.3f}s, "
          f"relay setup to health {ready-issued:.3f}s, command to health {ready-begin:.3f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("invocation")
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--public", action="store_true", help="only with verified fallback and idle gateway")
    parser.add_argument("--fast", action="store_true", help="prestart compatible wrappers and retain vision")
    parser.add_argument("--check", action="store_true", help="exercise transfer to each relay, then release")
    a = parser.parse_args()
    require(re.fullmatch("[a-f0-9]{32}", a.invocation), "need unit invocation")
    require(all(re.fullmatch(TAG, v) for v in (a.old, a.new)), "use local TensorFold tags")
    with (RUNTIME / "dsv41-swap.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        swap(a.invocation, a.old, a.new, a.public, a.check, a.fast)
