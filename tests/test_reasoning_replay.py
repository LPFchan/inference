import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import grimoire.proxy.llama as llama_proxy
from grimoire.proxy.reasoning_replay import ReasoningReplayCache


class ReasoningReplayCacheTests(unittest.TestCase):
    def test_restores_placeholder_and_missing_reasoning_verbatim(self):
        cache = ReasoningReplayCache()
        raw = "  step 1\nstep 2  "
        cache.remember("u1", "DeepSeek-V4.1-Flash-1214", ["call_a", "call_b"], raw)
        cache.remember("u1", "DeepSeek-V4.1-Flash-1214", ["call_c"], raw)

        messages = [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "reasoning_content": " ",
                "tool_calls": [
                    {"id": "call_a", "type": "function", "function": {"name": "exec", "arguments": "{}"}},
                    {"id": "call_b", "type": "function", "function": {"name": "exec", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_a", "content": "ok"},
            {"role": "tool", "tool_call_id": "call_b", "content": "ok"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "call_c", "type": "function", "function": {"name": "exec", "arguments": "{}"}},
                ],
            },
        ]

        restored = cache.restore_messages(messages, user_hash="u1", model_name="DeepSeek-V4.1-Flash-1214")
        self.assertEqual(restored, 2)
        # Parallel tool calls share one reasoning block and must not duplicate it.
        self.assertEqual(messages[1]["reasoning_content"], raw)
        self.assertEqual(messages[4]["reasoning_content"], raw)

    def test_caps_repeated_ids_and_total_restored_bytes_per_request(self):
        cache = ReasoningReplayCache()
        cache.remember("u1", "m1", ["call_1"], "a" * 100)
        cache.remember("u1", "m1", ["call_2"], "b" * 100)

        messages = [
            {"role": "assistant", "reasoning_content": " ", "tool_calls": [{"id": "call_1"}]},
            # Duplicate tool_call_id in the same request must not amplify payload size.
            {"role": "assistant", "reasoning_content": " ", "tool_calls": [{"id": "call_1"}]},
            # Second distinct id would exceed max_restore_bytes=150.
            {"role": "assistant", "reasoning_content": " ", "tool_calls": [{"id": "call_2"}]},
        ]

        restored = cache.restore_messages(messages, user_hash="u1", model_name="m1", max_restore_bytes=150)
        self.assertEqual(restored, 1)
        self.assertEqual(messages[0]["reasoning_content"], "a" * 100)
        self.assertEqual(messages[1]["reasoning_content"], " ")
        self.assertEqual(messages[2]["reasoning_content"], " ")

    def test_preserves_existing_reasoning_and_unknown_placeholders(self):
        cache = ReasoningReplayCache()
        cache.remember("u1", "m1", ["call_1"], "cached thought")

        messages = [
            {
                "role": "assistant",
                "reasoning_content": "client supplied thought",
                "tool_calls": [{"id": "call_1"}],
            },
            {
                "role": "assistant",
                "reasoning_content": " ",
                "tool_calls": [{"id": "call_unknown"}],
            },
        ]

        restored = cache.restore_messages(messages, user_hash="u1", model_name="m1")
        self.assertEqual(restored, 0)
        self.assertEqual(messages[0]["reasoning_content"], "client supplied thought")
        self.assertEqual(messages[1]["reasoning_content"], " ")

    def test_isolates_by_user_and_model(self):
        cache = ReasoningReplayCache()
        cache.remember("user-a", "model-a", ["call_1"], "secret-a")

        self.assertIsNone(cache.lookup("user-b", "model-a", "call_1"))
        self.assertIsNone(cache.lookup("user-a", "model-b", "call_1"))
        self.assertEqual(cache.lookup("user-a", "model-a", "call_1"), "secret-a")

    def test_ignores_whitespace_only_and_oversized_entries(self):
        cache = ReasoningReplayCache(max_bytes=16)
        cache.remember("u1", "m1", ["call_ws"], "   \n\t ")
        cache.remember("u1", "m1", ["call_big"], "x" * 32)
        self.assertIsNone(cache.lookup("u1", "m1", "call_ws"))
        self.assertIsNone(cache.lookup("u1", "m1", "call_big"))

    def test_ttl_and_lru_eviction(self):
        now = [100.0]
        cache = ReasoningReplayCache(max_entries=2, max_bytes=1024, ttl_seconds=60.0, clock=lambda: now[0])

        cache.remember("u1", "m1", ["call_1"], "first")
        now[0] = 110.0
        cache.remember("u1", "m1", ["call_2"], "second")
        # Touch call_1 so call_2 becomes least-recently-used.
        self.assertEqual(cache.lookup("u1", "m1", "call_1"), "first")
        now[0] = 120.0
        cache.remember("u1", "m1", ["call_3"], "third")

        self.assertEqual(cache.lookup("u1", "m1", "call_1"), "first")
        self.assertIsNone(cache.lookup("u1", "m1", "call_2"))
        self.assertEqual(cache.lookup("u1", "m1", "call_3"), "third")

        # Advance past call_1 TTL (created at 100.0, ttl=60 -> expired at 160.0).
        now[0] = 165.0
        self.assertIsNone(cache.lookup("u1", "m1", "call_1"))
        self.assertEqual(cache.lookup("u1", "m1", "call_3"), "third")


class _FakeActive:
    def __init__(self, name="DeepSeek-V4.1-Flash-1214"):
        self.name = name
        self.cfg = {"family": "deepseek-v4.1", "ctx-size": 400000, "aliases": ["DeepSeek-V4.1-Flash-1017"]}
        self.backend_type = "vllm-remote"
        self.supports_kv_slots = False
        self.port = None
        self.gpu = None

    async def get_backend_model_id(self):
        return self.name


class LlamaProxyReasoningReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_streaming_turn_records_and_next_turn_restores_placeholder(self):
        cache = ReasoningReplayCache()
        active = _FakeActive()
        sent_payloads = []
        responses = [
            # Turn 1: SSE stream with chunked reasoning_content + repeated tool call id
            [
                b'data: {"id":"1","model":"DeepSeek-V4.1-Flash-1214","choices":[{"index":0,"delta":{"reasoning_content":"Think "}}]}\n\n',
                b'data: {"id":"1","model":"DeepSeek-V4.1-Flash-1214","choices":[{"index":0,"delta":{"reasoning_content":"hard."}}]}\n\n',
                b'data: {"id":"1","model":"DeepSeek-V4.1-Flash-1214","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_42","type":"function","function":{"name":"exec","arguments":"{"}}]}}]}\n\n',
                b'data: {"id":"1","model":"DeepSeek-V4.1-Flash-1214","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_42","function":{"arguments":"}"}}]}}]}\n\n',
                b'data: {"id":"1","model":"DeepSeek-V4.1-Flash-1214","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n',
                b"data: [DONE]\n\n",
            ],
            # Turn 2: Non-streaming final answer
            [
                b'{"id":"2","model":"DeepSeek-V4.1-Flash-1214","choices":[{"index":0,"message":{"role":"assistant","content":"done"}}]}',
            ],
        ]

        class _FakeUpstream:
            def __init__(self, chunks, is_sse):
                self._chunks = chunks
                self.status_code = 200
                self.headers = {"content-type": "text/event-stream" if is_sse else "application/json"}

            async def aiter_raw(self):
                for c in self._chunks:
                    yield c

            async def aclose(self):
                return None

        class _FakeClient:
            def build_request(self, method, url, headers=None, json=None):
                return {"method": method, "url": url, "headers": headers or {}, "json": json}

            async def send(self, req, stream=False):
                sent_payloads.append(req["json"])
                idx = len(sent_payloads) - 1
                return _FakeUpstream(responses[idx], is_sse=(idx == 0))

        client = _FakeClient()
        with (
            patch.object(llama_proxy.registry, "resolve", return_value=active.name),
            patch.object(llama_proxy.registry, "get", return_value=active.cfg),
            patch.object(llama_proxy.registry, "get_family_defaults", return_value={}),
            patch.object(llama_proxy.plugin_manager, "before_request", side_effect=lambda p, *a: p),
            patch.object(llama_proxy.plugin_manager, "before_backend_request", side_effect=lambda p, *a: p),
            patch.object(llama_proxy.plugin_manager, "wrap_response_stream", side_effect=lambda s, *a: s),
            patch.object(llama_proxy, "get_proxy_client", return_value=client),
        ):
            # Turn 1 via alias
            resp1 = await llama_proxy._proxy_chat(
                "DeepSeek-V4.1-Flash-1017",
                {"messages": [{"role": "user", "content": "run"}], "stream": True},
                active,
                user_hash="user-1",
                record_usage=False,
                reasoning_cache=cache,
            )
            async for _ in resp1.body_iterator:
                pass

            # Turn 2 via canonical name with ocx's " " fallback placeholder
            turn2_payload = {
                "messages": [
                    {"role": "user", "content": "run"},
                    {
                        "role": "assistant",
                        "reasoning_content": " ",
                        "tool_calls": [
                            {"id": "call_42", "type": "function", "function": {"name": "exec", "arguments": "{}"}},
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_42", "content": "ok"},
                ],
                "stream": False,
            }
            resp2 = await llama_proxy._proxy_chat(
                "DeepSeek-V4.1-Flash-1214",
                turn2_payload,
                active,
                user_hash="user-1",
                record_usage=False,
                reasoning_cache=cache,
            )
            raw2 = b"".join([c async for c in resp2.body_iterator])
            self.assertEqual(json.loads(raw2)["choices"][0]["message"]["content"], "done")

        self.assertEqual(sent_payloads[1]["messages"][1]["reasoning_content"], "Think hard.")

    async def test_non_streaming_turn_records_vllm_reasoning_field(self):
        cache = ReasoningReplayCache()
        active = _FakeActive()
        sent_payloads = []
        body1 = json.dumps({
            "id": "1",
            "model": active.name,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "reasoning": "Planned carefully.",
                    "tool_calls": [{"id": "call_ns", "type": "function", "function": {"name": "exec", "arguments": "{}"}}],
                },
            }],
        }).encode()
        body2 = b'{"id":"2","model":"DeepSeek-V4.1-Flash-1214","choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}]}'

        class _FakeUpstream:
            def __init__(self, body):
                self._body = body
                self.status_code = 200
                self.headers = {"content-type": "application/json"}

            async def aiter_raw(self):
                yield self._body

            async def aclose(self):
                return None

        class _FakeClient:
            def build_request(self, method, url, headers=None, json=None):
                return {"method": method, "url": url, "headers": headers or {}, "json": json}

            async def send(self, req, stream=False):
                sent_payloads.append(req["json"])
                return _FakeUpstream(body1 if len(sent_payloads) == 1 else body2)

        client = _FakeClient()
        with (
            patch.object(llama_proxy.registry, "resolve", return_value=active.name),
            patch.object(llama_proxy.registry, "get", return_value=active.cfg),
            patch.object(llama_proxy.registry, "get_family_defaults", return_value={}),
            patch.object(llama_proxy.plugin_manager, "before_request", side_effect=lambda p, *a: p),
            patch.object(llama_proxy.plugin_manager, "before_backend_request", side_effect=lambda p, *a: p),
            patch.object(llama_proxy.plugin_manager, "wrap_response_stream", side_effect=lambda s, *a: s),
            patch.object(llama_proxy, "get_proxy_client", return_value=client),
        ):
            r1 = await llama_proxy._proxy_chat(
                active.name,
                {"messages": [{"role": "user", "content": "go"}], "stream": False},
                active,
                user_hash="u2",
                record_usage=False,
                reasoning_cache=cache,
            )
            async for _ in r1.body_iterator:
                pass

            r2 = await llama_proxy._proxy_chat(
                active.name,
                {
                    "messages": [
                        {"role": "user", "content": "go"},
                        {"role": "assistant", "reasoning_content": " ", "tool_calls": [{"id": "call_ns"}]},
                        {"role": "tool", "tool_call_id": "call_ns", "content": "done"},
                    ],
                    "stream": False,
                },
                active,
                user_hash="u2",
                record_usage=False,
                reasoning_cache=cache,
            )
            async for _ in r2.body_iterator:
                pass

        self.assertEqual(sent_payloads[1]["messages"][1]["reasoning_content"], "Planned carefully.")


if __name__ == "__main__":
    unittest.main()
