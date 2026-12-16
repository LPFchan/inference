"""Linux-only tests for single-use weight transfers. No CUDA or Docker needed."""
import contextlib
import hashlib
import io
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import Mock, patch

import bank
import handoff
import image_swap
import standby


def digest(data):
    return hashlib.sha256(data).hexdigest()


class TransferTest(unittest.TestCase):
    def exchange(self, change, activation=None):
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
            name = handoff.NAME
            if activation is not None:
                name += "-" + "1"*32
                r, w = os.pipe()
                pipe = stack.enter_context(os.fdopen(r, "r"))
                with os.fdopen(w, "wb") as writer:
                    writer.write(activation)
                stack.enter_context(patch.object(handoff.sys, "stdin", pipe))
                peer = stack.enter_context(patch.object(handoff, "check_peer"))
            with patch.object(handoff, "accept", side_effect=[old, new]) as accept:
                handoff.keep(None, "old", "new", "0", None, name)
                self.assertEqual(accept.call_args.args[-1], name)
                if activation is not None:
                    peer.assert_called_once_with(new, "new", "0", None, handoff.NAME)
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

    def test_standby_rechecks_renamed_peer_and_closes_on_cancel(self):
        self.exchange(False, b"+")
        for cancel in (b"", b"-"):
            count = len(os.listdir("/proc/self/fd"))
            with self.assertRaises(SystemExit):
                self.exchange(False, cancel)
            self.assertEqual(count, len(os.listdir("/proc/self/fd")))

    def test_standby_must_never_start_cold(self):
        with patch.dict(os.environ, {"DSV41_STANDBY": "1"}, clear=True):
            with self.assertRaisesRegex(ValueError, "standby requires"):
                bank.Owner(["engine"])

    def test_changed_inputs_while_the_receiver_waits_never_reach_the_engine(self):
        count = len(os.listdir("/proc/self/fd"))
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as st:
            control = Path(tmp) / "control"
            st.enter_context(patch.multiple(bank, CONTROL=control, SOCKET=control / "rank"))
            st.enter_context(patch.dict(os.environ, {"DSV41_WEIGHT_TRANSFER": "a"*32}, clear=True))
            st.enter_context(patch.object(bank, "identity", side_effect=["before", "portable", "after"]))
            st.enter_context(patch.object(bank.signal, "signal"))
            spawn = st.enter_context(patch.object(bank.Owner, "spawn"))
            st.enter_context(patch.object(handoff, "transfer", return_value=(os.memfd_create("weights"), "0"*64)))
            with self.assertRaisesRegex(ValueError, "input changed"):
                bank.Owner(["engine"]).run()
            spawn.assert_not_called()
            self.assertFalse(control.exists())
        self.assertEqual(count, len(os.listdir("/proc/self/fd")))

    def test_both_wrappers_wait_for_the_new_invocation_and_ticket(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            holders = [Mock(stdin=io.BytesIO()) for _ in range(2)]
            for bad in ("old ticket", "new other"):
                (folder / "active").write_text(bad)
                with self.assertRaisesRegex(RuntimeError, "wrong activation"):
                    standby.release(folder, "new", "ticket", holders)
                self.assertTrue(all(p.stdin.getvalue() == b"" for p in holders))
            (folder / "active").write_text("new ticket\n")
            standby.release(folder, "new", "ticket", holders)
            self.assertTrue(all(p.stdin.getvalue() == b"+" for p in holders))

    def test_standby_requires_compatible_vision_and_live_receivers(self):
        base = dict(Id=standby.BASE_ID, RootFS=dict(Layers=["pytorch"]))
        labels = {"tf.bank.standby": "1", "tf.changeset": "splitmx-resident-v2", "tf.bank.snapshot": "abc"}

        def image(layer="pytorch", env="VISION=1", **changes):
            return dict(RootFS=dict(Layers=[layer] + ["tf"]*5),
                        Config=dict(Labels={**labels, **changes}, Env=[env, "TF_SSE_PACE=1"]))

        standby.vision_compatible(base, image(), image())
        for bad in (image("other"), image(env="VISION=0"), image(**{"tf.bank.standby": "0"}),
                    image(**{"tf.bank.snapshot": "changed"})):
            with self.assertRaises(RuntimeError):
                standby.vision_compatible(base, image(), bad)
        with patch.object(standby.subprocess, "check_output", side_effect=["target:true", "target:false"]):
            with self.assertRaisesRegex(RuntimeError, "receiver unavailable"):
                standby.confirm_waiting(["ssh"], "id", "target", [])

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
        for fast in (False, True):
            with self.subTest(fast=fast):
                self.busy_after_export(fast)

    def busy_after_export(self, fast):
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
            replace(standby, "connection")
            replace(standby, "stage")
            replace(standby, "encoder", return_value="e"*64)
            replace(image_swap, "confirm")
            discard = replace(standby, "discard")
            reserve = replace(standby, "reserve")
            cancel = replace(image_swap, "both")
            stop = replace(image_swap, "stop")
            with self.assertRaisesRegex(RuntimeError, "busy"):
                image_swap.swap("invocation", "old", "new", True, False, fast)
            self.assertEqual(discard.call_count, int(fast))
            reserve.assert_not_called()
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

    def test_failed_promotion_restores_the_previous_image_before_cold_start(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as st:
            folder = Path(tmp)
            env, stamp, marker = (folder / f for f in ("keys.env", "prepared", "ticket"))
            env.write_text("old")
            stamp.write_text("before")
            unit = dict(InvocationID="a"*32, ActiveState="active", NRestarts="0")
            starts = []

            def run(cmd, timeout=15):
                if cmd[0] == "ss":
                    return ""
                self.assertEqual(cmd, image_swap.SYSTEM + ["start", image_swap.UNIT])
                starts.append((env.read_text(), stamp.read_text(), marker.exists()))
                unit.update(InvocationID="b"*32, ActiveState="active")

            recovery = Mock()
            st.enter_context(patch.object(image_swap.reload, "verify"))
            st.enter_context(patch.multiple(image_swap, ENV=env, STAMP=stamp, MARKER=marker, STAGE=folder,
                field=unit.__getitem__, run=run, stop=lambda *_: unit.update(ActiveState="inactive"),
                configuration=Mock(return_value=(("old", "before"), ("new", "after"))),
                relays=lambda *_: contextlib.nullcontext([]),
                channels=contextlib.nullcontext, confirm=Mock(), both=Mock(), idle=Mock(), healthy=Mock(),
                export=Mock(return_value=["a", "b"]), wait_ready=recovery))
            st.enter_context(patch.multiple(standby, connection=contextlib.nullcontext, stage=Mock(),
                discard=Mock(), confirm_waiting=Mock(), encoder=Mock(return_value="e"*64),
                release=Mock(side_effect=RuntimeError("promotion failed"))))
            with self.assertRaisesRegex(RuntimeError, "promotion failed"):
                image_swap.swap(unit["InvocationID"], "old", "new", False, False, True)
            self.assertEqual(starts, [("new", "after", True), ("old", "before", False)])
            recovery.assert_called_once_with(unit["InvocationID"], 420)


if __name__ == "__main__":
    unittest.main()
