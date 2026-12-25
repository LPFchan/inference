import json

import pytest

from grimoire.proxy import anthropic
from grimoire.proxy.sse import _extract_usage


def body(**fields):
    return anthropic.to_messages({"model": "claude", "messages": [{"role": "user", "content": "hi"}], **fields})


def test_conversation_with_tools_and_images():
    sent = body(messages=[
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "reasoning_content": "hmm", "tool_calls": [
            {"id": "call.1:a", "type": "function", "function": {"name": "w", "arguments": '{"city":"Seoul"}'}},
            {"id": "b", "type": "function", "function": {"name": "w", "arguments": "{broken"}}]},
        {"role": "tool", "tool_call_id": "call.1:a", "content": "3C"},
        {"role": "tool", "tool_call_id": "b", "content": ""},
        {"role": "user", "content": [{"type": "text", "text": " "},
                                     {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
                                     {"type": "image_url", "image_url": {"url": "https://x.test/a.png"}}]},
    ])
    assert sent["system"] == [{"type": "text", "text": "Be brief."}]
    assert sent["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "weather?"}]},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "call_1_a", "name": "w", "input": {"city": "Seoul"}},
            {"type": "tool_use", "id": "b", "name": "w", "input": {"arguments": "{broken"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "call_1_a", "content": [{"type": "text", "text": "3C"}]},
            {"type": "tool_result", "tool_use_id": "b"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}},
            {"type": "image", "source": {"type": "url", "url": "https://x.test/a.png"}}]},
    ]
    assert sent["cache_control"] == {"type": "ephemeral"}


def test_thinking_and_tool_choice():
    tools = [{"type": "function", "function": {"name": "w"}}]
    assert body()["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert "temperature" not in body(temperature=0)
    assert body(reasoning_effort="max")["output_config"] == {"effort": "max"}
    off = body(reasoning_effort="none", temperature=1.5)
    assert off["thinking"] == {"type": "disabled"} and off["temperature"] == 1 and "output_config" not in off
    # Claude refuses to think when made to call a tool.
    forced = body(tools=tools, tool_choice="required", parallel_tool_calls=False, reasoning_effort="high")
    assert forced["thinking"] == {"type": "disabled"}
    assert forced["tool_choice"] == {"type": "any", "disable_parallel_tool_use": True}
    assert body(tools=tools, tool_choice="none", parallel_tool_calls=False)["tool_choice"] == {"type": "none"}
    assert body(tools=tools)["tools"][0]["input_schema"] == {"type": "object"}
    assert body(max_tokens=5)["max_tokens"] == 5


def test_fable_always_thinks_and_falls_back_from_forced_tool_choice():
    tools = [{"type": "function", "function": {"name": "w"}}]
    default = body(model="claude-fable-5-2", reasoning_effort="xhigh")
    assert default["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert default["output_config"] == {"effort": "xhigh"}

    minimized = body(model="claude-fable-5-2", reasoning_effort="none", temperature=0.7)
    assert minimized["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert minimized["output_config"] == {"effort": "low"}
    assert "temperature" not in minimized

    forced_any = body(
        model="claude-fable-5-2", tools=tools, tool_choice="required",
        parallel_tool_calls=False, reasoning_effort="high",
    )
    assert forced_any["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert forced_any["output_config"] == {"effort": "high"}
    assert forced_any["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}

    forced_named = body(
        model="claude-fable-5-2", tools=tools,
        tool_choice={"type": "function", "function": {"name": "w"}},
    )
    assert forced_named["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert forced_named["tool_choice"] == {"type": "auto"}


async def reply(data, streaming, size=7):
    async def stream():
        for i in range(0, len(data), size):
            yield data[i:i + size]

    return [chunk async for chunk in anthropic.from_messages(stream(), streaming)]


EVENTS = [
    {"type": "message_start", "message": {"id": "msg", "model": "claude", "usage": {
        "input_tokens": 1, "cache_read_input_tokens": 90, "cache_creation_input_tokens": 9, "output_tokens": 1}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "음"}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "x"}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "안녕"}},
    {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "t", "name": "w"}},
    {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"a":1}'}},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 20}},
    {"type": "message_stop"},
]


def sse(events):
    return b"".join(f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n".encode() for e in events)


@pytest.mark.anyio
async def test_stream():
    raw = b"".join(await reply(sse(EVENTS), True))
    *lines, done = [line[6:] for line in raw.split(b"\n\n") if line]
    chunks = [json.loads(line) for line in lines]
    assert done == b"[DONE]"
    deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
    assert deltas[:4] == [
        {"role": "assistant"}, {"reasoning_content": "음"}, {"content": "안녕"},
        {"tool_calls": [{"index": 0, "id": "t", "type": "function", "function": {"name": "w", "arguments": ""}}]}]
    assert deltas[4] == {"tool_calls": [{"index": 0, "function": {"arguments": '{"a":1}'}}]}
    assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"
    assert chunks[-1]["usage"] == {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                                   "prompt_tokens_details": {"cached_tokens": 90}}
    assert _extract_usage(raw)["cached_tokens"] == 90


@pytest.mark.anyio
async def test_stream_error_breaks_the_reply():
    data = sse(EVENTS[:5] + [{"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}])
    with pytest.raises(RuntimeError, match="Overloaded"):
        await reply(data, True)


@pytest.mark.anyio
async def test_whole_reply():
    message = {"id": "msg", "model": "claude", "stop_reason": "max_tokens", "usage": {"input_tokens": 3, "output_tokens": 2},
               "content": [{"type": "thinking", "thinking": "hm", "signature": "x"}, {"type": "text", "text": "yes"}]}
    data = json.loads((await reply(json.dumps(message).encode(), False))[0])
    assert data["choices"] == [{"index": 0, "finish_reason": "length",
                                "message": {"role": "assistant", "content": "yes", "reasoning_content": "hm"}}]
    assert data["usage"]["prompt_tokens"] == 3
