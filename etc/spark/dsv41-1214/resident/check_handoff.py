"""Linux-only tests for single-use weight transfers. No CUDA or Docker needed."""
import contextlib
import hashlib
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

import bank
import handoff
import image_swap


def digest(data):
    return hashlib.sha256(data).hexdigest()


class TransferTest(unittest.TestCase):
    def exchange(self, change):
        identity, layout = digest(b"snapshot"), digest(b"layout")
        message = dict(identity=identity, layout=layout)
        with contextlib.ExitStack() as stack:
            sender, old, receiver, new = (stack.enter_context(sock)
                                          for _ in range(2) for sock in socket.socketpair(
                                              socket.AF_UNIX, socket.SOCK_SEQPACKET))
            weight_fd = os.memfd_create("weights")
            try:
                os.write(weight_fd, b"committed bytes")
                handoff.send(sender, message, weight_fd)
            finally:
                os.close(weight_fd)
            handoff.send(receiver, dict(identity=identity if not change else digest(b"another"), layout=None))
            with patch.object(handoff, "accept", side_effect=[old, new]):
                handoff.keep(None, "old", "new", "0", None)
            sender.close()
            response, imported = handoff.receive(receiver, 1)
            try:
                self.assertFalse(os.get_inheritable(imported))
                self.assertEqual(response, message)
                self.assertEqual(os.pread(imported, 32, 0), b"committed bytes")
            finally:
                os.close(imported)

    def test_no_publisher_needed_after_export(self):
        self.exchange(False)

    def test_mismatch_releases_all_references(self):
        count = len(os.listdir("/proc/self/fd"))
        with self.assertRaisesRegex(ValueError, "incompatible import"):
            self.exchange(True)
        self.assertEqual(count, len(os.listdir("/proc/self/fd")))

    def test_reject_extra_descriptors_and_truncation(self):
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with a, b, tempfile.TemporaryFile() as handle:
            for size, n in ((1, 2), (1500, 1), (1, 3)):
                count = len(os.listdir("/proc/self/fd"))
                socket.send_fds(a, [b"x" * size], [handle.fileno()] * n)
                with self.assertRaises(ValueError):
                    handoff.receive(b, 1)
                self.assertEqual(count, len(os.listdir("/proc/self/fd")))

    def test_require_compatible_images(self):
        labels = {k: digest(k.encode()) for k in ("tf.bank.abi", "tf.bank.snapshot", "tf.aot.sha256")}
        with patch.object(handoff, "image", side_effect=[("a", labels), ("b", dict(labels))]):
            self.assertEqual(handoff.check_images("a", "b"), ("a", "b"))
        for key in labels:
            with patch.object(handoff, "image", side_effect=[("a", labels), ("b", {**labels, key: digest(b"new")})]):
                with self.assertRaisesRegex(ValueError, "changed"):
                    handoff.check_images("a", "b")
        with patch.object(handoff, "image", return_value=("a", labels)):
            with self.assertRaisesRegex(ValueError, "same image"):
                handoff.check_images("a", "a")

    def test_cancel_before_launch(self):
        with patch.object(handoff.select, "select", return_value=([handoff.sys.stdin], [], [])):
            with self.assertRaises(SystemExit) as cancelled:
                with handoff.accept(None, 0, "", "", ""):
                    self.fail("accepted a cancelled transfer")
            self.assertEqual(cancelled.exception.code, 0)
        with patch.object(handoff.select, "select", return_value=([], [], [])):
            with self.assertRaisesRegex(ValueError, "expired"):
                with handoff.accept(None, 0, "", "", ""):
                    self.fail("accepted an expired transfer")

    def test_transfer_identity_covers_the_rank_and_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            def resolve(name):
                return Path(tmp, name.lstrip("/"))

            pins = resolve("/opt/tensorfold/snapshot")
            pins.mkdir(parents=True)
            for name in ("pack", "rank0", "rank1", "abi"):
                (pins / name).write_text(name)
            for path in ("model/config.json", "assets/aot/aot.json", "engram/table", "bin/server"):
                f = resolve(path)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(path)
            stack.enter_context(patch.object(bank, "Path", side_effect=resolve))
            mount = stack.enter_context(patch.object(os, "statvfs"))
            mount.return_value.f_flag = os.ST_RDONLY
            args = ["/bin/server", "serve", "--context", "400000"]
            stack.enter_context(patch.dict(os.environ, TF_TP_RANK="0", TF_SSE_PACE="0"))
            original = bank.identity(args)
            transfer = bank.identity(args, portable=True)
            resolve("/bin/server").write_text("a new build")
            os.environ["TF_SSE_PACE"] = "1"
            os.environ["TF_DSV41_PREFILL_PIECES"] = "1"
            self.assertNotEqual(original, bank.identity(args))
            self.assertEqual(transfer, bank.identity(args, portable=True))
            self.assertNotEqual(transfer, bank.identity(args[:-1] + ["1000"], portable=True))
            with patch.dict(os.environ, TF_TP_RANK="1"):
                self.assertNotEqual(transfer, bank.identity(args, portable=True))
            (pins / "rank1").write_text("different prepared weights")
            self.assertNotEqual(transfer, bank.identity(args, portable=True))
            mount.return_value.f_flag = 0
            with self.assertRaisesRegex(ValueError, "read-only"):
                bank.identity(args, portable=True)

    def test_busy_after_export_releases_handles_without_stopping(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as st:
            def replace(obj, name, **kwargs):
                return st.enter_context(patch.object(obj, name, **kwargs))

            replace(image_swap, "MARKER", new=Path(tmp) / "ticket")
            replace(image_swap.reload, "verify", side_effect=[None, RuntimeError("busy")])
            replace(image_swap, "configuration", return_value=(("old", "a"), ("new", "b")))
            holders = replace(image_swap, "relays")
            replace(image_swap, "channels")
            replace(image_swap.time, "sleep")
            replace(image_swap, "export", return_value=["layout0", "layout1"])
            cancel = replace(image_swap, "both")
            stop = replace(image_swap, "stop")
            with self.assertRaisesRegex(RuntimeError, "busy"):
                image_swap.swap("invocation", "old", "new", True, False)
            self.assertEqual(cancel.call_args.args[1], "cancel")
            holders.return_value.__exit__.assert_called_once()
            stop.assert_not_called()
            self.assertFalse(image_swap.MARKER.exists())

    def test_rollback_on_marker_write_error_and_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / "keys.env"
            stamp = Path(tmp) / "prepared"
            env.write_text("old")
            stamp.write_text("stamp")
            write = image_swap.write

            def inject(path, value):
                if path == stamp:
                    raise OSError("test failure")
                write(path, value)

            with patch.multiple(image_swap, ENV=env, STAMP=stamp, write=inject):
                with self.assertRaisesRegex(OSError, "test failure"):
                    image_swap.install(("old", "stamp"), ("new", "changed"))
                self.assertEqual(env.read_text(), "old")
                stamp.write_text("other")
                with self.assertRaisesRegex(RuntimeError, "configuration changed"):
                    image_swap.install(("old", "stamp"), ("new", "changed"))
                self.assertEqual(stamp.read_text(), "other")


if __name__ == "__main__":
    unittest.main()
