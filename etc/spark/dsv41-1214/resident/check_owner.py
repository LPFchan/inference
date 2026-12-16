"""Linux CPU tests for the resident loader. Run with Python 3.11+."""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import struct
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import bank
import pin
import reload


def mock_rank():
    mode, fd, *expected = os.environ[bank.KEY].split(":")
    stamp = hashlib.sha256(b"fake-layout").digest()
    if mode == "publish":
        data = os.memfd_create("fake-weights")
        os.write(data, b"rank0")
        with socket.socket(fileno=int(fd)) as sock:
            socket.send_fds(sock, [stamp], [data])
        os.close(data)
    elif mode == "reuse" and expected == [stamp.hex()] and os.pread(int(fd), 5, 0) == b"rank0":
        os.close(int(fd))
    else:
        raise RuntimeError("invalid weight import")
    Path("ready").write_text(str(os.getpid()))
    signal.pause()


def wait_for(predicate):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise TimeoutError("rank did not reach expected state")


def call(verb, token="cd" * 16):
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as sock:
        sock.settimeout(2)
        sock.connect(str(bank.SOCKET))
        sock.sendall(f"{verb} {token}".encode())
        return json.loads(sock.recv(2048))


class ResidentTest(unittest.TestCase):
    def test_busy_after_prepare_leaves_both_ranks_running(self):
        ready = [{"pid": pid, "layout": "ready", "armed": False} for pid in (11, 22)]
        states = [{"live": {"connections": n, "waiting": 0}} for n in (0, 1)]
        with patch.object(reload, "both", return_value=ready) as send, \
                patch.object(reload, "healthy", side_effect=states), \
                patch.object(reload.time, "sleep") as wait:
            with self.assertRaisesRegex(RuntimeError, "server busy"):
                reload.replace([], "invocation", "image", True, reload.now())
        wait.assert_called_once_with(2)
        self.assertEqual([c.args[1] for c in send.call_args_list], ["status", "prepare", "cancel"])
        self.assertEqual(len({c.args[2] for c in send.call_args_list}), 1)

    def test_partial_prepare_cancels(self):
        ready = [{"pid": pid, "layout": "ready", "armed": False} for pid in (11, 22)]
        with patch.object(reload, "both", side_effect=[ready, RuntimeError("worker refused"), ready]) as send, \
                patch.object(reload, "healthy", return_value={"live": {"connections": 0, "waiting": 0}}):
            with self.assertRaisesRegex(RuntimeError, "worker refused"):
                reload.replace([], "invocation", "image", False, reload.now())
        self.assertEqual([c.args[1] for c in send.call_args_list], ["status", "prepare", "cancel"])

    def test_transfer_and_identity(self):
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "rank"]
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
            stamp = Path(tmp) / "stamp"
            stamp.write_text("cold")
            control = Path(tmp) / "work"
            with patch.multiple(bank, CONTROL=control, SOCKET=control / "rank", identity=lambda _: stamp.read_text()):
                pid = os.fork()
                if pid == 0:
                    os._exit(bank.Owner(command).run())
                try:
                    wait_for(lambda: bank.SOCKET.exists() and call("status")["layout"])
                    self.assertIn("error", call("stop"))
                    self.assertIn("error", call("prepare", "test"))
                    self.assertIn("error", call("start"))
                    self.assertTrue(call("prepare")["armed"])
                    self.assertIn("error", call("stop", "ab" * 16))
                    self.assertFalse(call("cancel")["armed"])
                    stamp.write_text("changed")
                    self.assertIn("error", call("prepare"))
                    stamp.write_text("cold")
                    ready = Path("ready")
                    for generation in range(2, 5):
                        old = call("prepare")
                        self.assertTrue(old["armed"])
                        wait_for(lambda: ready.exists() and ready.read_text() == str(old["pid"]))
                        self.assertIn("error", call("prepare"))
                        self.assertIsNone(call("stop")["pid"])
                        new = call("start")
                        self.assertEqual(new["generation"], generation)
                        self.assertFalse(new["armed"])
                        self.assertNotEqual(new["pid"], old["pid"])
                        wait_for(lambda: ready.read_text() == str(new["pid"]))
                        self.assertEqual(new["layout"], old["layout"])
                finally:
                    os.kill(pid, signal.SIGTERM)
                    self.assertEqual(os.waitpid(pid, 0), (pid, 0))
                self.assertFalse(control.exists())

    def test_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "L0.bin"
            header = struct.pack("<8sII", pin.MAGIC, 2, 1)
            digest = hashlib.sha256(b"data").digest()
            header += pin.ENTRY.pack(0, 1, 1, 0, 1, 0, 0, 0, 4096, 4, digest) + b"w"
            data = header.ljust(4096, b"\0") + b"data"
            path.write_bytes(data)
            self.assertEqual(pin.header_digest(path), hashlib.sha256(header).digest())
            for bad in (data[:10], data[:-1], b"X" + data[1:], data.replace(digest, bytes(32))):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    pin.header_digest(path)

    def test_envelope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "model.safetensors"
            path.write_bytes(struct.pack("<Q", 2) + b"{}abcd")
            original = pin.envelope(root)
            path.write_bytes(struct.pack("<Q", 2) + b"{}1234")
            self.assertEqual(original, pin.envelope(root))  # Prepared data has separate SHA checks.
            path.write_bytes(struct.pack("<Q", 2) + b"[]1234")
            self.assertNotEqual(original, pin.envelope(root))
            with self.assertRaisesRegex(ValueError, "incomplete model"):
                (root / "sums").write_text("")
                pin.checkpoint(root, root / "sums")


if __name__ == "__main__":
    if sys.argv[1:] == ["rank"]:
        mock_rank()
    else:
        unittest.main()
