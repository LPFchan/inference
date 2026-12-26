"""Chat completions over the Claude Messages API.

Anthropic's own OpenAI-compatible route has no prompt caching, returns no
thinking and ignores the reasoning effort, so chat requests for
api.anthropic.com are translated to /v1/messages and its replies back.
"""

import json
import re
import time
from typing import Any

from grimoire.proxy.streaming import iter_sse_json_stream

URL = "https://api.anthropic.com"
# The Messages API requires a limit. Every current Claude model allows this one.
DEFAULT_MAX_TOKENS = 64000
_FINISH = {"tool_use": "tool_calls", "max_tokens": "length",
           "model_context_window_exceeded": "length", "refusal": "content_filter"}


def is_anthropic(cfg):
    return str(cfg.get("remote-url") or "").startswith(URL)


def _always_thinks(model):
    # Fable models reject thinking.type="disabled" and forced tool_choice ("any"/"tool").
    return "fable" in str(model or "").lower()


def _blocks(content):
    """OpenAI message content as Claude blocks. Claude refuses blank text blocks."""
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    blocks = []
    for part in content or []:
        if part.get("type") == "text" and (part.get("text") or "").strip():
            blocks.append({"type": "text", "text": part["text"]})
        elif part.get("type") == "image_url":
            url = part["image_url"]
            url = url["url"] if isinstance(url, dict) else url
            inline = re.match(r"data:([^;,]+);base64,", url)
            source = ({"type": "base64", "media_type": inline[1], "data": url[inline.end():]}
                      if inline else {"type": "url", "url": url})
            blocks.append({"type": "image", "source": source})
    return blocks


def _tool_id(value):
    """Another model's earlier calls may carry ids Claude refuses."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", str(value or "")) or "call"


def _tool_input(arguments):
    try:
        value = json.loads(arguments or "{}")
    except (TypeError, ValueError):
        value = None
    return value if isinstance(value, dict) else {"arguments": arguments}


def _messages(messages):
    """Split OpenAI messages into Claude's system blocks and alternating turns."""
    system, turns = [], []

    def add(role, blocks):
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"].extend(blocks)
        elif blocks:
            turns.append({"role": role, "content": blocks})

    for message in messages:
        role = message.get("role")
        blocks = _blocks(message.get("content"))
        if role in ("system", "developer"):
            system.extend(blocks)
        elif role == "tool":
            result: dict[str, Any] = {"type": "tool_result", "tool_use_id": _tool_id(message.get("tool_call_id"))}
            if blocks:
                result["content"] = blocks
            add("user", [result])
        elif role == "assistant":
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                blocks.append({"type": "tool_use", "id": _tool_id(call.get("id")), "name": function.get("name"),
                               "input": _tool_input(function.get("arguments"))})
            add("assistant", blocks)
        else:
            add("user", blocks)
    return system, turns


def _tool(tool):
    function = tool["function"]
    return {
        "name": function["name"],
        "description": function.get("description") or "",
        "input_schema": {"type": "object", **(function.get("parameters") or {})},
        # Without it a long argument, such as a whole file, arrives in one piece at the end.
        "eager_input_streaming": True,
    }


def to_messages(payload):
    """Translate a chat completions request body."""
    system, turns = _messages(payload.get("messages") or [])
    body = {
        "model": payload["model"],
        "max_tokens": payload.get("max_completion_tokens") or payload.get("max_tokens") or DEFAULT_MAX_TOKENS,
        "messages": turns,
        "stream": bool(payload.get("stream")),
        # Caches up to the last message, so the next turn rereads the conversation at a tenth of the price.
        "cache_control": {"type": "ephemeral"},
    }
    if system:
        body["system"] = system
    if payload.get("stop"):
        stop = payload["stop"]
        body["stop_sequences"] = [stop] if isinstance(stop, str) else stop

    always_thinks = _always_thinks(payload.get("model"))
    choice, forced = payload.get("tool_choice"), False
    if payload.get("tools"):
        body["tools"] = [_tool(tool) for tool in payload["tools"]]
        tool_choice: dict[str, Any] | None = None
        if choice == "none":
            tool_choice = {"type": "none"}
        elif choice == "required":
            if always_thinks:
                tool_choice = {"type": "auto"}
            else:
                tool_choice, forced = {"type": "any"}, True
        elif isinstance(choice, dict):
            if always_thinks:
                tool_choice = {"type": "auto"}
            else:
                tool_choice, forced = {"type": "tool", "name": choice["function"]["name"]}, True
        elif payload.get("parallel_tool_calls") is False:
            tool_choice = {"type": "auto"}
        if payload.get("parallel_tool_calls") is False and choice != "none" and tool_choice is not None:
            tool_choice["disable_parallel_tool_use"] = True
        if tool_choice is not None:
            body["tool_choice"] = tool_choice

    effort = payload.get("reasoning_effort")
    if not always_thinks and (effort in ("none", "off") or forced):
        # Claude does not think when made to call a tool, and takes a temperature only when it does not think.
        body["thinking"] = {"type": "disabled"}
        if payload.get("temperature") is not None:
            body["temperature"] = min(payload["temperature"], 1)
    else:
        body["thinking"] = {"type": "adaptive", "display": "summarized"}
        if always_thinks and effort in ("none", "off"):
            effort = "low"
        if effort:
            body["output_config"] = {"effort": effort}
    return body


def _usage(usage):
    cached = usage.get("cache_read_input_tokens") or 0
    prompt = (usage.get("input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0) + cached
    output = usage.get("output_tokens") or 0
    return {"prompt_tokens": prompt, "completion_tokens": output, "total_tokens": prompt + output,
            "prompt_tokens_details": {"cached_tokens": cached}}


def _completion(message):
    blocks = message.get("content") or []
    reply: dict[str, Any] = {"role": "assistant", "content": "".join(b["text"] for b in blocks if b["type"] == "text")}
    thinking = "".join(b["thinking"] for b in blocks if b["type"] == "thinking")
    if thinking:
        reply["reasoning_content"] = thinking
    calls = [{"id": b["id"], "type": "function",
              "function": {"name": b["name"], "arguments": json.dumps(b["input"], ensure_ascii=False)}}
             for b in blocks if b["type"] == "tool_use"]
    if calls:
        reply["tool_calls"] = calls
    return {"id": message["id"], "object": "chat.completion", "created": int(time.time()), "model": message["model"],
            "choices": [{"index": 0, "message": reply, "finish_reason": _FINISH.get(message.get("stop_reason"), "stop")}],
            "usage": _usage(message.get("usage") or {})}


async def _events(stream):
    async for event in iter_sse_json_stream(stream):
        yield event


async def from_messages(stream, streaming):
    """Translate a successful Messages reply into a chat completion or its SSE chunks."""
    if not streaming:
        yield json.dumps(_completion(json.loads(b"".join([chunk async for chunk in stream])))).encode()
        return

    head, usage, calls = {}, {}, {}

    def chunk(**fields):
        return b"data: " + json.dumps({**head, "choices": [], **fields}, ensure_ascii=False).encode() + b"\n\n"

    def delta(finish_reason=None, **fields):
        return chunk(choices=[{"index": 0, "delta": fields, "finish_reason": finish_reason}])

    async for event in _events(stream):
        kind = event.get("type")
        if kind == "message_start":
            message = event["message"]
            usage.update(message.get("usage") or {})
            head = {"id": message["id"], "object": "chat.completion.chunk", "created": int(time.time()),
                    "model": message["model"]}
            yield delta(role="assistant")
        elif kind == "content_block_start" and event["content_block"]["type"] == "tool_use":
            block, index = event["content_block"], len(calls)
            calls[event["index"]] = index
            yield delta(tool_calls=[{"index": index, "id": block["id"], "type": "function",
                                     "function": {"name": block["name"], "arguments": ""}}])
        elif kind == "content_block_delta":
            part = event["delta"]
            if part["type"] == "text_delta":
                yield delta(content=part["text"])
            elif part["type"] == "thinking_delta":
                yield delta(reasoning_content=part["thinking"])
            elif part["type"] == "input_json_delta" and event["index"] in calls:
                yield delta(tool_calls=[{"index": calls[event["index"]],
                                         "function": {"arguments": part["partial_json"]}}])
        elif kind == "message_delta":
            usage.update(event.get("usage") or {})
            yield delta(_FINISH.get(event["delta"].get("stop_reason"), "stop"))
        elif kind == "message_stop":
            yield chunk(usage=_usage(usage))
            yield b"data: [DONE]\n\n"
        elif kind == "error":
            # Break the connection too: a client that skips the error must not take the reply for a whole one.
            yield chunk(error=event["error"])
            raise RuntimeError(f"Claude API ended the reply: {event['error'].get('message')}")
