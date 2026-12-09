import asyncio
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

import grimoire.entrypoint as entrypoint
from grimoire.proxy.sse import _extract_usage, _usage_from_object


class UsageExtractionTests(unittest.TestCase):

    def test_reads_prompt_tokens_details(self):
        out = _usage_from_object({"usage": {
            "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 80},
        }})
        self.assertEqual(out, {"input_tokens": 100, "output_tokens": 20, "cached_tokens": 80})

    def test_reads_input_tokens_details(self):
        out = _usage_from_object({"usage": {
            "input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
            "input_tokens_details": {"cached_tokens": 80},
        }})
        self.assertEqual(out, {"input_tokens": 100, "output_tokens": 20, "cached_tokens": 80})

    def test_no_cache_still_works(self):
        out = _usage_from_object({"usage": {"prompt_tokens": 5, "completion_tokens": 7}})
        self.assertEqual(out, {"input_tokens": 5, "output_tokens": 7})
        self.assertNotIn("cached_tokens", out)

    def test_zero_cached_is_absent(self):
        out = _usage_from_object({"usage": {
            "prompt_tokens": 5, "completion_tokens": 7,
            "prompt_tokens_details": {"cached_tokens": 0},
        }})
        self.assertEqual(out, {"input_tokens": 5, "output_tokens": 7})
        self.assertNotIn("cached_tokens", out)

    def test_details_without_cached_key(self):
        out = _usage_from_object({"usage": {
            "prompt_tokens": 5, "completion_tokens": 7,
            "prompt_tokens_details": {},
        }})
        self.assertEqual(out, {"input_tokens": 5, "output_tokens": 7})
        self.assertNotIn("cached_tokens", out)

    def test_does_not_parse_anthropic_shape(self):
        out = _usage_from_object({"usage": {
            "prompt_tokens": 100, "completion_tokens": 20,
            "cache_read_input_tokens": 80,
        }})
        self.assertNotIn("cached_tokens", out)

    def test_flat_cached_tokens_still_supported(self):
        out = _usage_from_object({"usage": {
            "prompt_tokens": 100, "completion_tokens": 20,
            "cached_tokens": 80,
        }})
        self.assertEqual(out["cached_tokens"], 80)

    def test_none_returns_none(self):
        self.assertIsNone(_usage_from_object(None))
        self.assertIsNone(_usage_from_object({}))
        self.assertIsNone(_usage_from_object({"usage": {}}))

    def test_zero_tokens_returns_none(self):
        self.assertIsNone(_usage_from_object({"usage": {"prompt_tokens": 0, "completion_tokens": 0}}))

    def test_large_non_streaming_json_records_usage_beyond_capture_cap(self):
        class FakeUsageStore:
            def __init__(self):
                self.records = []

            def record(self, *args, **kwargs):
                self.records.append((args, kwargs))

        # >1 MiB non-streaming JSON body with a decoy escaped \"usage\" in content
        # and the real usage object at the end.
        big_text = 'hello {"usage":{"prompt_tokens":999,"completion_tokens":999}} ' + ("A" * (1_300_000))
        payload_bytes = json.dumps({
            "id": "chatcmpl-big",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": big_text}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 420,
                "completion_tokens": 88,
                "total_tokens": 508,
                "prompt_tokens_details": {"cached_tokens": 120},
            },
        }).encode("utf-8")
        self.assertGreater(len(payload_bytes), entrypoint.MAX_USAGE_CAPTURE_BYTES)

        async def stream():
            step = 65536
            for i in range(0, len(payload_bytes), step):
                yield payload_bytes[i : i + step]

        async def consume(it):
            return b"".join([chunk async for chunk in it])

        fake_usage = FakeUsageStore()
        old_usage_store = entrypoint.usage_store
        try:
            entrypoint.usage_store = fake_usage
            out = asyncio.run(consume(entrypoint._record_response_stream(
                stream(),
                user_hash="user-big",
                conversation_id=None,
                model_name="big-model",
                model_cfg={"cost": {"input": 1.0, "output": 2.0}},
                payload={"stream": False},
                record_usage=True,
            )))
            self.assertEqual(len(out), len(payload_bytes))
            self.assertEqual(len(fake_usage.records), 1)
            args, kwargs = fake_usage.records[0]
            self.assertEqual(args, ("user-big", "big-model", 420, 88))
            self.assertEqual(kwargs["cache_read_input_tokens"], 120)
        finally:
            entrypoint.usage_store = old_usage_store

    def test_large_non_streaming_json_with_leading_usage_still_extracts(self):
        # JSON where "usage" appears near the start before a >1 MiB content field.
        raw = (
            '{"id":"c1","usage":{"prompt_tokens":15,"completion_tokens":25},'
            '"choices":[{"message":{"content":"' + ("B" * 1_300_000) + '"}}]}'
        ).encode("utf-8")

        class FakeUsageStore:
            def __init__(self):
                self.records = []

            def record(self, *args, **kwargs):
                self.records.append((args, kwargs))

        async def stream():
            step = 65536
            for i in range(0, len(raw), step):
                yield raw[i : i + step]

        async def consume(it):
            return b"".join([chunk async for chunk in it])

        fake_usage = FakeUsageStore()
        old_usage_store = entrypoint.usage_store
        try:
            entrypoint.usage_store = fake_usage
            asyncio.run(consume(entrypoint._record_response_stream(
                stream(),
                user_hash="user-head",
                conversation_id=None,
                model_name="head-model",
                model_cfg={"cost": {}},
                payload={"stream": False},
                record_usage=True,
            )))
            self.assertEqual(len(fake_usage.records), 1)
            self.assertEqual(fake_usage.records[0][0], ("user-head", "head-model", 15, 25))
        finally:
            entrypoint.usage_store = old_usage_store


if __name__ == "__main__":
    unittest.main()