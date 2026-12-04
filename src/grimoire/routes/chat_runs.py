"""Durable server-side chat run route handlers (/history/{id}/runs*)."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from grimoire import config
from grimoire.auth import is_admin, require_api
from grimoire.chat_mcp import McpServerConfig
from grimoire.chat_runs import chat_run_manager

router = APIRouter()
logger = logging.getLogger(__name__)


def _parse_mcp_servers(raw: Any) -> list[McpServerConfig]:
    if not isinstance(raw, list):
        return []
    servers: list[McpServerConfig] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        srv_id = str(item.get("id") or "").strip()
        if not url or not srv_id:
            continue
        name = str(item.get("name") or srv_id).strip() or srv_id
        raw_headers = item.get("headers")
        headers = (
            {str(k): str(v) for k, v in raw_headers.items() if isinstance(v, str)}
            if isinstance(raw_headers, dict)
            else {}
        )
        servers.append(McpServerConfig(id=srv_id, name=name, url=url, headers=headers))
    return servers


@router.get("/chat-runs/capabilities")
async def get_chat_run_capabilities(request: Request):
    """Advertise server-run features supported by this Grimoire instance."""
    require_api(request)
    return {
        "clientTools": True,
        "webBundle": True,
        "optmem": True,
        "fileAttachments": True,
    }


@router.post("/history/{conversation_id}/runs")
async def start_chat_run(conversation_id: str, request: Request):
    """Start a durable background chat turn for a conversation."""
    sub, user_hash = require_api(request)
    try:
        data = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON") from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="Body must be a JSON object")

    model = data.get("model")
    if not isinstance(model, str) or not model.strip():
        raise HTTPException(status_code=400, detail="Missing 'model'")

    content = data.get("content")
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise HTTPException(status_code=400, detail="'content' must be a string")

    parent_id = data.get("parentId")
    if parent_id is not None and not isinstance(parent_id, str):
        raise HTTPException(status_code=400, detail="'parentId' must be a string or null")

    attachments = data.get("attachments") if isinstance(data.get("attachments"), list) else None
    citations = data.get("citations") if isinstance(data.get("citations"), list) else None
    aspect_ratio = data.get("aspectRatio") if isinstance(data.get("aspectRatio"), str) else None
    reasoning_effort = (
        data.get("reasoningEffort") if isinstance(data.get("reasoningEffort"), str) else None
    )
    system_prompt = data.get("systemPrompt") if isinstance(data.get("systemPrompt"), str) else ""
    local_date = data.get("localDate") if isinstance(data.get("localDate"), str) else None
    mcp_servers = _parse_mcp_servers(data.get("mcpServers"))
    fleet = data.get("fleet") if isinstance(data.get("fleet"), dict) else None
    client_tools = data.get("clientTools") if isinstance(data.get("clientTools"), list) else None
    client_session_id = (
        data.get("clientSessionId") if isinstance(data.get("clientSessionId"), str) else None
    )
    mcp_session = request.headers.get(config.INTERNAL_MCP_SESSION_HEADER, "")

    try:
        run, user_msg, assistant_msg = await chat_run_manager.start_run(
            user_hash=user_hash,
            user_sub=sub,
            is_admin_caller=is_admin(request),
            conversation_id=conversation_id,
            parent_id=parent_id,
            content=content,
            model=model.strip(),
            attachments=attachments,
            citations=citations,
            aspect_ratio=aspect_ratio,
            reasoning_effort=reasoning_effort,
            system_prompt=system_prompt,
            local_date=local_date,
            mcp_servers=mcp_servers,
            mcp_session=mcp_session,
            fleet=fleet,
            client_tools=client_tools,
            client_session_id=client_session_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "runId": run.run_id,
        "conversationId": conversation_id,
        "status": run.status,
        "userMessage": user_msg,
        "assistantMessage": assistant_msg,
        "title": run.title,
    }


@router.get("/history/{conversation_id}/run")
async def get_active_chat_run(conversation_id: str, request: Request):
    """Return the active run snapshot for a conversation (or null when idle)."""
    _, user_hash = require_api(request)
    run_id = request.query_params.get("runId")
    if run_id:
        run = chat_run_manager.get_run(user_hash, conversation_id, run_id)
    else:
        run = chat_run_manager.get_active_run(user_hash, conversation_id)
    return {"run": run.to_status_dict() if run else None}


@router.get("/history/{conversation_id}/runs/{run_id}/events")
async def stream_chat_run_events(conversation_id: str, run_id: str, request: Request):
    """Resumable SSE stream for a server-side chat run.

    Disconnecting from this endpoint does not cancel the run. Clients pass `?after=<seq>`
    (or `Last-Event-ID`) on reconnect to replay missed events without duplicating output.
    """
    _, user_hash = require_api(request)
    run = chat_run_manager.get_run(user_hash, conversation_id, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")

    raw_after = request.query_params.get("after") or request.headers.get("last-event-id") or "0"
    try:
        cursor = max(0, int(raw_after))
    except ValueError:
        cursor = 0

    async def event_iter():
        nonlocal cursor
        idx = 0
        try:
            while True:
                events = run.events
                while idx < len(events):
                    seq, ev_name, payload = events[idx]
                    idx += 1
                    if seq <= cursor:
                        continue
                    cursor = seq
                    yield f"id: {seq}\nevent: {ev_name}\ndata: {payload}\n\n".encode("utf-8")

                if run.stream_closed and idx >= len(run.events):
                    return

                waiter = run.notify
                if idx < len(run.events) or run.stream_closed:
                    continue
                await waiter.wait()
        except asyncio.CancelledError:
            # Subscriber disconnected (e.g. phone slept / PWA closed); run keeps going.
            return

    return StreamingResponse(
        event_iter(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/history/{conversation_id}/runs/{run_id}/question")
async def answer_chat_run_question(conversation_id: str, run_id: str, request: Request):
    """Deliver user answers (or dismissal) for a pending `question` tool call."""
    _, user_hash = require_api(request)
    run = chat_run_manager.get_run(user_hash, conversation_id, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    try:
        data = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON") from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="Body must be a JSON object")

    request_id = data.get("requestId")
    if not isinstance(request_id, str) or not request_id.strip():
        raise HTTPException(status_code=400, detail="Missing 'requestId'")

    raw_answers = data.get("answers")
    answers: list[list[str]] | None
    if raw_answers is None:
        answers = None
    elif isinstance(raw_answers, list):
        answers = [
            [str(item) for item in row] if isinstance(row, list) else [str(row)]
            for row in raw_answers
        ]
    else:
        raise HTTPException(status_code=400, detail="'answers' must be a list of string lists or null")

    answered = run.answer_question(request_id.strip(), answers)
    return {"answered": answered, "runId": run_id, "requestId": request_id.strip()}


@router.post("/history/{conversation_id}/runs/{run_id}/tool-result")
async def submit_chat_run_tool_result(conversation_id: str, run_id: str, request: Request):
    """Deliver a locally-executed client tool result for a pending `client_tool_required` event."""
    _, user_hash = require_api(request)
    run = chat_run_manager.get_run(user_hash, conversation_id, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    try:
        data = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON") from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="Body must be a JSON object")

    request_id = data.get("requestId")
    if not isinstance(request_id, str) or not request_id.strip():
        raise HTTPException(status_code=400, detail="Missing 'requestId'")

    if run.client_session_id:
        caller_session = data.get("clientSessionId")
        if not isinstance(caller_session, str) or caller_session.strip() != run.client_session_id:
            raise HTTPException(status_code=403, detail="Client tool result session mismatch")

    result_payload = {
        "output": data.get("output") if isinstance(data.get("output"), str) else "",
        "error": data.get("error") if isinstance(data.get("error"), str) else None,
        "isError": bool(data.get("isError")),
        "screenshotDataUrl": data.get("screenshotDataUrl")
        if isinstance(data.get("screenshotDataUrl"), str)
        else None,
        "screenshotDataUrls": data.get("screenshotDataUrls")
        if isinstance(data.get("screenshotDataUrls"), list)
        else None,
    }
    accepted = run.submit_client_tool_result(request_id.strip(), result_payload)
    return {"accepted": accepted, "runId": run_id, "requestId": request_id.strip()}


@router.post("/history/{conversation_id}/runs/{run_id}/steer")
async def steer_chat_run(conversation_id: str, run_id: str, request: Request):
    """Queue a non-interrupting mid-turn steer onto an active server-side chat run."""
    _, user_hash = require_api(request)
    run = chat_run_manager.get_run(user_hash, conversation_id, run_id)
    if run is None:
        return {"accepted": False}
    try:
        data = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON") from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="Body must be a JSON object")

    content = data.get("content")
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise HTTPException(status_code=400, detail="'content' must be a string")

    steer_id = data.get("steerId") if isinstance(data.get("steerId"), str) else None
    attachments = data.get("attachments") if isinstance(data.get("attachments"), list) else None
    citations = data.get("citations") if isinstance(data.get("citations"), list) else None

    if not content.strip() and not attachments and not citations:
        raise HTTPException(
            status_code=400,
            detail="Steer message must contain content, attachments, or citations",
        )

    steer = run.enqueue_steer(
        steer_id=steer_id,
        content=content,
        attachments=attachments,
        citations=citations,
    )
    if steer is None:
        return {"accepted": False}
    return {"accepted": True, "steer": steer}


@router.delete("/history/{conversation_id}/runs/{run_id}/steer/{steer_id}")
async def cancel_chat_run_steer(
    conversation_id: str, run_id: str, steer_id: str, request: Request
):
    """Cancel a queued mid-turn steer before it is injected."""
    _, user_hash = require_api(request)
    run = chat_run_manager.get_run(user_hash, conversation_id, run_id)
    if run is None:
        return {"cancelled": False}
    cancelled = run.cancel_steer(steer_id)
    return {"cancelled": cancelled, "runId": run_id, "steerId": steer_id}


@router.post("/history/{conversation_id}/runs/{run_id}/stop")
async def stop_chat_run(conversation_id: str, run_id: str, request: Request):
    """Explicitly cancel a running server-side chat turn."""
    _, user_hash = require_api(request)
    run = chat_run_manager.get_run(user_hash, conversation_id, run_id)
    if run is None:
        return {"stopped": False}
    stopped = await chat_run_manager.stop_run(run)
    return {"stopped": stopped, "runId": run_id}


@router.post("/history/{conversation_id}/stop")
async def stop_conversation_run(conversation_id: str, request: Request):
    """Explicitly cancel any active server-side chat turn for a conversation."""
    _, user_hash = require_api(request)
    stopped = await chat_run_manager.stop_conversation(user_hash, conversation_id)
    return {"stopped": stopped, "conversationId": conversation_id}
