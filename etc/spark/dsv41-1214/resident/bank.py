#!/usr/bin/python3
"""Hold this container's sealed allocation across idle, coordinated rank replacements."""
import hashlib
import json
import os
from pathlib import Path
import selectors
import signal
import socket
import stat
import subprocess
import sys
import time

# The container entry point runs in isolated mode. Load only the sibling helper.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import handoff

CONTROL = Path("/run/tf-weight-bank")
SOCKET = CONTROL / "rank"
KEY = "TF_DSV41_WEIGHT_BANK"


def identity(argv, *, portable=False):
    """Only reattach to the same immutable checkpoint, assets, image and command."""
    h = hashlib.sha256(os.fsencode(repr(argv)))
    for folder in (Path("/model"), Path("/assets"), Path("/engram")):
        if not (os.statvfs(folder).f_flag & os.ST_RDONLY):
            raise ValueError("requires read-only mounts")
        for p in sorted(folder.rglob("*")):
            s = p.lstat()
            if stat.S_ISDIR(s.st_mode):
                continue
            if not stat.S_ISREG(s.st_mode):
                raise ValueError(f"unresolved input {p}")
            h.update(os.fsencode(repr((str(p), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns))))
    files = [Path("/model/config.json"), Path("/assets/aot/aot.json")]
    if portable:
        # Retain the checkpoint, exact prepared ranks, loader ABI and rank environment.
        # Only scheduling and SSE pacing differ between the two builds.
        pins = Path("/opt/tensorfold/snapshot")
        files.extend(pins / name for name in ("pack", "rank0", "rank1", "abi"))
        changeable = {"TF_SSE_PACE", "TF_DSV41_PREFILL_PIECES", "TF_DSV41_PREFILL_DECODE_ROWS"}
        settings = sorted((k, v) for k, v in os.environ.items()
                          if k.startswith(("TF_", "TENSORFOLD_", "CUDA_VISIBLE_", "NVIDIA_VISIBLE_"))
                          and k not in changeable)
        h.update(os.fsencode(repr(settings)))
    else:
        files.append(Path(argv[0]))
    for p in files:
        with p.open("rb") as f:
            h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()


def emit(event, **kw):
    print("weight-bank", json.dumps({"event": event, "at": time.time(), **kw}), flush=True)


def ctl(action, ticket):
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as ch:
        ch.settimeout(20)
        ch.connect(str(SOCKET))
        ch.sendall(f"{action} {ticket}".encode())
        data = json.loads(ch.recv(4096))
        print(json.dumps(data), flush=True)
        return int("error" in data)


class Owner:
    def __init__(self, argv):
        if KEY in os.environ:
            raise ValueError(f"{KEY} is private to the launcher")
        self.transfer = os.environ.pop("DSV41_WEIGHT_TRANSFER", "")
        if os.environ.get("DSV41_STANDBY") == "1" and not self.transfer:
            raise ValueError("standby requires an existing weight transfer")
        self.argv = argv
        self.source = identity(argv)
        self.fd = None
        self.layout = None
        self.engine = None
        self.controls = False
        self.ticket = ""
        self.expires = 0
        self.generation = 0
        self.exit = False
        self.to_child, self.from_child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)

    def spawn(self):
        if self.engine is not None or self.exit:
            raise RuntimeError("rank not stopped")
        if self.generation == 0 and self.fd is None:
            fd = self.to_child.fileno()
            value = f"publish:{fd}"
        else:
            if self.fd is None or self.layout is None:
                raise RuntimeError("no sealed allocation")
            fd = self.fd
            value = f"reuse:{fd}:{self.layout}"
        self.engine = subprocess.Popen(self.argv, pass_fds=(fd,), env={**os.environ, KEY: value})
        self.generation += 1
        self.to_child.close()
        emit("spawn", generation=self.generation, pid=self.engine.pid, source=self.source)

    def receive(self):
        data, fds, flags, _ = socket.recv_fds(self.from_child, 64, 1, socket.MSG_CMSG_CLOEXEC)
        if len(data) != 32 or len(fds) != 1 or flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC):
            raise RuntimeError("missing or incomplete weight handoff")
        self.fd, self.layout = fds[0], data.hex()
        os.set_inheritable(self.fd, False)
        if identity(self.argv) != self.source:
            raise RuntimeError("input changed during loading")
        emit("sealed", layout=self.layout, source=self.source)

    def halt(self):
        if self.engine is None:
            return
        engine = self.engine
        engine.terminate()
        try:
            status = engine.wait(timeout=3)
        except subprocess.TimeoutExpired:
            engine.kill()
            status = engine.wait(timeout=5)
        self.engine = None
        emit("stopped", pid=engine.pid, code=status)

    def command(self, verb, key):
        if verb == "prepare":
            if (self.ticket or self.fd is None or self.engine is None or self.engine.poll() is not None
                    or len(key) != 32 or any(c not in "0123456789abcdef" for c in key)):
                raise ValueError("rank unavailable")
            if self.source != identity(self.argv):
                raise ValueError("input identity changed, cold load required")
            self.ticket = key
            self.expires = time.monotonic() + 25
        elif verb != "status":
            if not key or key != self.ticket or time.monotonic() >= self.expires:
                raise ValueError("unprepared command")
            if verb == "export":
                if self.engine is None or self.engine.poll() is not None or identity(self.argv) != self.source:
                    raise ValueError("rank changed during transfer")
                handoff.transfer(key, identity(self.argv, portable=True), self.layout, self.fd)
                emit("exported", layout=self.layout)
            elif verb == "stop":
                self.halt()
            elif verb == "start":
                if self.source != identity(self.argv):
                    raise ValueError("input identity changed, cold load required")
                self.spawn()
                self.ticket = ""
            elif verb == "cancel" and self.engine is not None and self.engine.poll() is None:
                self.ticket = ""
            else:
                raise ValueError("incompatible command")
        return {"generation": self.generation, "pid": self.engine.pid if self.engine else None,
                "layout": self.layout, "source": self.source, "armed": bool(self.ticket)}

    def terminate(self, *_):
        self.exit = True

    def serve(self):
        signal.signal(signal.SIGINT, self.terminate)
        signal.signal(signal.SIGTERM, self.terminate)
        CONTROL.mkdir(mode=0o700)
        self.controls = True
        with selectors.DefaultSelector() as sel, socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listen:
            listen.bind(str(SOCKET))
            listen.listen(2)
            sel.register(listen, selectors.EVENT_READ)
            if self.transfer:
                # Fail closed. A second cold allocation would exhaust unified memory.
                self.fd, self.layout = handoff.transfer(self.transfer, identity(self.argv, portable=True))
                self.from_child.close()
                # A staged import can wait through an entire service stop. Check
                # the mounts again before the new process maps the allocation.
                if identity(self.argv) != self.source:
                    raise ValueError("input changed while waiting for weights")
                emit("imported", layout=self.layout, source=self.source)
            else:
                sel.register(self.from_child, selectors.EVENT_READ)
            self.spawn()
            while not self.exit:
                if self.ticket and time.monotonic() > self.expires:
                    self.ticket = ""
                if not self.ticket and (self.engine is None or self.engine.poll() is not None):
                    return 1
                for event, _ in sel.select(timeout=.1):
                    if event.fileobj is self.from_child:
                        sel.unregister(self.from_child)
                        self.receive()
                        self.from_child.close()
                    else:
                        client, _ = listen.accept()
                        with client:
                            client.settimeout(1)
                            try:
                                cmd, key = client.recv(256).decode().split(" ", 1)
                                reply = self.command(cmd, key)
                            except (ValueError, OSError, RuntimeError) as e:
                                reply = {"error": str(e)}
                            try:
                                client.sendall(json.dumps(reply).encode())
                            except OSError:
                                pass
        return 0

    def run(self):
        try:
            return self.serve()
        finally:
            self.halt()
            if self.fd is not None:
                os.close(self.fd)
            self.to_child.close()
            self.from_child.close()
            if self.controls:
                SOCKET.unlink(missing_ok=True)
                CONTROL.rmdir()


def main():
    if sys.argv[1:] == ["pipe"]:
        for line in sys.stdin:
            verb, token = line.strip().split()
            ctl(verb, token)
        return
    if sys.argv[1] == "ctl":
        sys.exit(ctl(sys.argv[2], sys.argv[3] if len(sys.argv) == 4 else ""))
    # The original pack is rechecked when sealing a new snapshot. This
    # image only consumes the pinned rank images and the matching metadata.
    import runpy
    envelope = runpy.run_path("/opt/tensorfold/bin/pin.py")["envelope"]
    expected = Path("/opt/tensorfold/snapshot/pack").read_bytes()
    if len(expected) != 64 or envelope(Path("/model")) != expected[32:]:
        raise ValueError("checkpoint metadata mismatch")
    sys.exit(Owner(sys.argv[1:]).run())


if __name__ == "__main__":
    main()
