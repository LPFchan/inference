"""Stage the two CPU wrappers while the serving engines still own the GPUs."""
import contextlib
import datetime
import json
import re
import select
import socket
import subprocess
import time

import handoff
from reload import CONTAINER, WORKER, require

VISION = "dsv41-1214-vision"
# The resident Dockerfile adds five TensorFold-only layers to this PyTorch runtime.
BASE = "tensorfold-dsv41:segments-c2967321fbbb"
BASE_ID = "sha256:92e7de765831d4f71efee16a45590219927df428f7c2e222d5ef4c55abe1f7ff"


def vision_compatible(base, current, target):
    require(base["Id"] == BASE_ID, "unexpected vision base")
    for image in (current, target):
        require(image["RootFS"]["Layers"][:-5] == base["RootFS"]["Layers"]
                and image["Config"]["Labels"].get("tf.changeset") == "splitmx-resident-v2",
                "different vision runtime")
    before, after = current["Config"], target["Config"]
    require(before["Labels"]["tf.bank.snapshot"] == after["Labels"]["tf.bank.snapshot"],
            "different vision model")
    require(after["Labels"].get("tf.bank.standby") == "1", "receiver needs standby support")
    ignore = ("TF_SSE_PACE=", "TF_DSV41_PREFILL_PIECES=", "TF_DSV41_PREFILL_DECODE_ROWS=")
    require({x for x in before["Env"] if not x.startswith(ignore)}
            == {x for x in after["Env"] if not x.startswith(ignore)}, "vision environment changed")


def encoder(root, target):
    vision, rank = json.loads(handoff.docker("inspect", VISION, CONTAINER))
    vision_compatible(*json.loads(handoff.docker("image", "inspect", BASE, vision["Image"], target)))
    code = root / "recipe/tools/vision"
    model, = [m["Source"] for m in rank["Mounts"] if m["Destination"] == "/model" and not m["RW"]]
    binds = {m["Destination"]: m["Source"] for m in vision["Mounts"] if not m["RW"] and m["Type"] == "bind"}
    require(binds == {"/model": model, "/vision": str(code)}, "vision mounts changed")
    config = vision["Config"]
    args = ["/vision/vision_encoder.py", "--model", "/model", "--host", "127.0.0.1",
            "--port", "18950", "--max-images", "50", "--max-rows", "40000"]
    require(config["Entrypoint"] == ["python3"] and config["Cmd"] == args and
            "VISION_PRELOAD=1" in config["Env"] and vision["State"]["Running"], "unexpected encoder")
    started = datetime.datetime.fromisoformat(vision["State"]["StartedAt"]).timestamp()
    require(all(not p.is_symlink() and p.stat().st_ctime < started for p in [code, *code.rglob("*")]),
            "encoder code changed since launch")
    with socket.create_connection(("127.0.0.1", 18950), timeout=1):
        pass
    return vision["Id"]


@contextlib.contextmanager
def connection(folder):
    """One bounded SSH connection for the launcher's short worker commands."""
    folder.mkdir(mode=0o700)
    mux = str(folder / "ssh")
    cmd = WORKER[:-1] + ["-M", "-S", mux, WORKER[-1], "echo ready; cat >/dev/null"]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as master:
            try:
                require(select.select([master.stdout], [], [], 10)[0] and master.stdout.readline(64) == b"ready\n",
                        "worker SSH connection failed")
                yield WORKER[:-1] + ["-S", mux, WORKER[-1]]
            finally:
                master.stdin.close()
                try:
                    master.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    master.terminate()
    finally:
        for filename in ("ssh", "hold", "next", "active", "start.lock"):
            (folder / filename).unlink(missing_ok=True)
        folder.rmdir()


def stage(root, image, ticket):
    # Refuse an old launcher before it can treat --standby as a normal start.
    recipe = root / "recipe"
    require("  --standby)" in (recipe / "start.sh").read_text() and
            "dsv41-1214-stage/hold" in (recipe / "stop.sh").read_text(), "apply standby.patch first")
    subprocess.run(["bash", "-ceu", """
        set -a; source ../keys/keys.env; set +a
        export IMAGE="$1"
        exec ./start.sh --standby "$2"
    """, "standby", image, ticket], cwd=recipe, check=True, timeout=30, stdin=subprocess.DEVNULL)


def discard(worker, ticket):
    # Only the unique temporary names. A promoted container has already been renamed.
    name = CONTAINER + "-" + ticket
    for host in ([], worker):
        subprocess.run(host + ["docker", "rm", "-f", name], timeout=15, stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def confirm_waiting(worker, ticket, image, holders):
    """Do not stop a healthy service for a receiver that has already exited."""
    for host in ([], worker):
        command = ["docker", "inspect", "-f", "{{.Config.Image}}:{{.State.Running}}", CONTAINER + "-" + ticket]
        state = subprocess.check_output(host + command, text=True, timeout=5, stdin=subprocess.DEVNULL).strip()
        require(state == image + ":true", "receiver unavailable")
    require(all(p.poll() is None for p in holders), "relay exited before shutdown")


def reserve(folder, invocation, vision):
    require(re.fullmatch("[0-9a-f]{32}", invocation) and re.fullmatch("[0-9a-f]{64}", vision),
            "invalid service or vision ID")
    with (folder / "hold").open("x") as f:
        f.write(f"{invocation} {vision} {int(time.time()) + 60}\n")


def release(folder, invocation, ticket, holders):
    until = time.monotonic() + 25
    flag = folder / "active"
    while not flag.exists():
        require(time.monotonic() < until and all(p.poll() is None for p in holders),
                "new launcher failed before activation")
        time.sleep(.02)
    require(flag.read_text().split() == [invocation, ticket], "wrong activation")
    for holder in holders:
        holder.stdin.write(b"+")
        holder.stdin.flush()
