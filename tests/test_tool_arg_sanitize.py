import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

os.environ.setdefault("GRIMOIRE_HISTORY_PATH", str(Path(tempfile.gettempdir()) / "grimoire-test-history.sqlite3"))
os.environ.setdefault("GRIMOIRE_USAGE_PATH", str(Path(tempfile.gettempdir()) / "grimoire-test-usage.sqlite3"))

from grimoire.plugins.tool_arg_sanitize import ToolArgSanitizePlugin, _try_repair_json_object


def _msg(arguments):
    return {
        "role": "assistant",
        "tool_calls": [{"id": "c1", "type": "function",
                        "function": {"name": "do_thing", "arguments": arguments}}],
    }


def _args(payload):
    return payload["messages"][0]["tool_calls"][0]["function"]["arguments"]


class ToolArgSanitizeTests(unittest.TestCase):

    def setUp(self):
        self.p = ToolArgSanitizePlugin()

    def run_plugin(self, arguments):
        payload = {"messages": [_msg(arguments)]}
        return self.p.before_request(payload, "qwen3.6-mtp-27B", {"family": "qwen"})

    def test_unrecoverable_and_empty_arguments_normalize_to_empty_object(self):
        for broken in ("{", "", '{"path": "/home/user/ba'):
            out = self.run_plugin(broken)
            self.assertEqual(_args(out), "{}")

    def test_recoverable_missing_closers_are_repaired(self):
        self.assertEqual(json.loads(_args(self.run_plugin('{"a": 1, "b": 2'))), {"a": 1, "b": 2})
        self.assertEqual(_try_repair_json_object('{"a": [1, 2'), {"a": [1, 2]})

    def test_valid_non_string_and_disabled_pass_through(self):
        self.assertEqual(json.loads(_args(self.run_plugin('{"path": "/etc/hosts"}'))), {"path": "/etc/hosts"})
        payload = {"messages": [_msg({"already": "object"})]}
        self.assertEqual(_args(self.p.before_request(payload, "m", {})), {"already": "object"})
        self.p.set_enabled(False)
        self.assertEqual(_args(self.run_plugin("{")), "{")


if __name__ == "__main__":
    unittest.main()
