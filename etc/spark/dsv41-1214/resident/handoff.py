"""A bounded, single-use relay for *one local GPU*. No FD leaves the machine."""
import contextlib
import json
import os
from pathlib import Path
import re
import select
import socket
import struct
import subprocess
import sys
import time

NAME = "dsv41-1214-exl3-tf"
TTL = 120


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def directory(ticket):
    require(re.fullmatch("[0-9a-f]{32}", ticket), "invalid transfer ticket")
    return ".bank-" + ticket


def send(sock, message, fd=None):
    raw = json.dumps(message).encode()
    require(len(raw) < 1024, "oversize message")
    sent = sock.send(raw) if fd is None else socket.send_fds(sock, [raw], [fd])
    require(sent == len(raw), "short message")


def receive(sock, count):
    raw, fds, flags, _ = socket.recv_fds(sock, 1024, 2, socket.MSG_CMSG_CLOEXEC)
    try:
        require(not flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC) and len(fds) == count, "bad fd count")
        msg = json.loads(raw)
        require(isinstance(msg, dict), "invalid message")
        if fds:
            os.set_inheritable(fds[0], False)
        return msg, fds[0] if fds else None
    except BaseException:
        for fd in fds:
            os.close(fd)
        raise


def transfer(ticket, identity, layout=None, fd=None):
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as ch:
        # A staged receiver runs only the CPU wrapper until the old unit
        # has stopped and the new unit has installed both memory guards.
        standby = fd is None and os.environ.pop("DSV41_STANDBY", "") == "1"
        ch.settimeout(90 if standby else 10)
        ch.connect("/sessions/" + directory(ticket) + "/socket")
        send(ch, {"identity": identity, "layout": layout}, fd)
        reply, new_fd = receive(ch, int(fd is None))
        if reply.get("identity") != identity or not re.fullmatch("[0-9a-f]{64}", str(reply.get("layout"))):
            if new_fd is not None:
                os.close(new_fd)
            raise ValueError("wrong transfer identity")
        if fd is not None:
            require(reply["layout"] == layout, "wrong export layout")
        return new_fd, reply["layout"]


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, timeout=5).strip()


def image(tag):
    obj = json.loads(docker("image", "inspect", tag))[0]
    return obj["Id"], obj["Config"]["Labels"]


def running(image_id, rank, path=None, name=NAME):
    obj = json.loads(docker("inspect", name))[0]
    require(obj["State"]["Running"] and obj["Image"] == image_id, "unexpected running image")
    require("TF_TP_RANK=" + rank in obj["Config"]["Env"], "wrong rank")
    mount, = [m for m in obj["Mounts"] if m["Destination"] == "/sessions" and m["RW"] and m["Type"] == "bind"]
    sessions = Path(mount["Source"])
    require(sessions.stat().st_uid == os.getuid() and (path is None or sessions == path), "unexpected session mount")
    return sessions


def check_images(old, new):
    source, before = image(old)
    target, after = image(new)
    require(source != target, "use reload.py for the same image")
    for key in ("tf.bank.abi", "tf.bank.snapshot", "tf.aot.sha256"):
        require(re.fullmatch("[0-9a-f]{64}", str(before.get(key))) and before[key] == after.get(key), "changed " + key)
    return source, target


@contextlib.contextmanager
def accept(listener, deadline, expected, rank, path, name=NAME):
    ready = select.select([listener, sys.stdin], [], [], max(0, deadline - time.monotonic()))[0]
    if sys.stdin in ready:
        # The coordinator closes the pipe on --check and on early return.
        # ExitStack still closes the sealed handle and removes the socket.
        raise SystemExit(0)
    require(ready == [listener], "transfer expired")
    ch, _ = listener.accept()
    with ch:
        ch.settimeout(8)
        check_peer(ch, expected, rank, path, name)
        yield ch


def check_peer(ch, expected, rank, path, name):
    pid, uid, _ = struct.unpack("3i", ch.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    require(uid == 0 and str(pid) in docker("top", name, "-eo", "pid").split()[1:], "wrong peer")
    running(expected, rank, path, name)


def activate(ch, target, rank, path, layout, deadline):
    print("staged " + layout, flush=True)
    if not select.select([sys.stdin], [], [], max(0, deadline - time.monotonic()))[0]:
        raise TimeoutError("activation expired")
    if sys.stdin.buffer.read(1) != b"+":
        raise SystemExit(0)
    # Verify that the same waiting process now owns the normal rank name.
    check_peer(ch, target, rank, path, NAME)


def keep(listener, source, target, rank, path, recipient=NAME):
    deadline = time.monotonic() + TTL
    print("ready", flush=True)
    with contextlib.ExitStack() as cleanup:
        with accept(listener, deadline, source, rank, path) as ch:
            msg, fd = receive(ch, 1)
            cleanup.callback(os.close, fd)
            for key in ("identity", "layout"):
                require(re.fullmatch("[0-9a-f]{64}", str(msg.get(key))), "invalid export")
            send(ch, msg)
        print("held " + msg["layout"], flush=True)
        with accept(listener, deadline, target, rank, path, recipient) as ch:
            ask, _ = receive(ch, 0)
            require(ask == {"identity": msg["identity"], "layout": None}, "incompatible import")
            if recipient != NAME:
                activate(ch, target, rank, path, msg["layout"], deadline)
            send(ch, msg, fd)
    print("sent " + msg["layout"], flush=True)


def relay(old, new, rank, ticket, mode="normal"):
    require(rank in ("0", "1"), "bad rank")
    source, target = check_images(old, new)
    require(mode in ("normal", "standby"), "unknown mode")
    recipient = NAME
    if mode == "standby":
        require(image(new)[1].get("tf.bank.standby") == "1", "incompatible standby receiver")
        recipient += "-" + ticket
    path = running(source, rank)
    # The full mount pathname exceeds Linux's sockaddr_un.sun_path.
    os.chdir(path)
    folder = directory(ticket)
    os.umask(0o077)
    os.mkdir(folder, 0o700)
    address = Path(folder) / "socket"
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
            listener.bind(str(address))
            listener.listen(1)
            keep(listener, source, target, rank, path, recipient)
    finally:
        address.unlink(missing_ok=True)
        Path(folder).rmdir()


if __name__ == "__main__":
    relay(*sys.argv[1:])
