"""Built-in artifact (`artifact_create`, `artifact_edit`) and clarifying `question` tools
for Grimoire's durable server-side chat runs.

Matches the exact schemas, normalization, and `message.extra` persistence format used by
desktop `Chat.app` (`crates/chat-runtime/src/{artifacts,question}.rs`) and web fallback
(`src/lib/{artifacts,question}.ts`).
"""

from __future__ import annotations

import base64
import copy
import re
import time
import uuid
from typing import Any

ARTIFACT_CREATE_TOOL_NAME = "artifact_create"
ARTIFACT_EDIT_TOOL_NAME = "artifact_edit"
QUESTION_TOOL_NAME = "question"


def is_artifact_tool(name: str) -> bool:
    return name in (ARTIFACT_CREATE_TOOL_NAME, ARTIFACT_EDIT_TOOL_NAME)


def is_question_tool(name: str) -> bool:
    return name == QUESTION_TOOL_NAME


_ARTIFACT_CONTENT_PROPERTIES: dict[str, Any] = {
    "name": {
        "type": "string",
        "description": "File name to show in the UI, including extension when known.",
    },
    "mime_type": {
        "type": "string",
        "description": (
            "MIME type for the content, such as text/markdown, text/html, image/svg+xml, "
            "application/json, image/png, or application/pdf."
        ),
    },
    "content": {
        "type": "string",
        "description": (
            "UTF-8 text content. Use this for text, markdown, HTML, SVG, JSON, source code, "
            "and other textual artifacts."
        ),
    },
    "content_base64": {
        "type": "string",
        "description": (
            "Base64-encoded bytes. Use this for binary files or when exact bytes must be preserved."
        ),
    },
}

ARTIFACT_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": ARTIFACT_CREATE_TOOL_NAME,
            "description": (
                "Create a file-like artifact for content the user asked to have as a file or document. "
                "If the user asks for a markdown file, code file, HTML page, SVG, document, JSON file, "
                "or any standalone file to open or revise later, use this tool instead of replying only "
                "with inline chat content. The UI automatically shows the artifact as an inline chat "
                "card and opens the preview pane."
            ),
            "parameters": {
                "type": "object",
                "properties": _ARTIFACT_CONTENT_PROPERTIES,
                "required": ["name", "mime_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": ARTIFACT_EDIT_TOOL_NAME,
            "description": (
                "Edit an existing artifact by artifact_id when revising a file or document that was "
                "already created with artifact_create. Provide replacement content/content_base64 and "
                "optionally a new name or MIME type. Prefer this over reposting the full file inline "
                "when the user asks for changes to the same artifact. The UI automatically shows the "
                "updated artifact and opens the preview pane."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "artifact_id": {
                        "type": "string",
                        "description": "The artifact_id returned by artifact_create.",
                    },
                    **_ARTIFACT_CONTENT_PROPERTIES,
                },
                "required": ["artifact_id"],
            },
        },
    },
]

QUESTION_TOOL_DEFINITION: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": QUESTION_TOOL_NAME,
        "description": (
            "Ask the user one or more clarifying questions before continuing. Each question can be "
            "single_choice, multiple_choice, or freeform. Choice questions also allow typing a "
            "custom answer by default."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {
                                "type": "string",
                                "enum": ["single_choice", "multiple_choice", "freeform"],
                                "description": (
                                    "Question type. single_choice picks one option, multiple_choice "
                                    "picks one or more options, freeform is typed answer only."
                                ),
                            },
                            "question": {
                                "type": "string",
                                "description": "The concrete question to ask the user.",
                            },
                            "header": {
                                "type": "string",
                                "description": "A short UI label for the question.",
                            },
                            "options": {
                                "type": "array",
                                "description": (
                                    "Available choices for single_choice or multiple_choice questions. "
                                    "Omit or leave empty for freeform."
                                ),
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "label": {
                                            "type": "string",
                                            "description": "Short user-facing option label.",
                                        },
                                        "description": {
                                            "type": "string",
                                            "description": "One sentence explaining the impact of choosing this option.",
                                        },
                                    },
                                    "required": ["label", "description"],
                                },
                            },
                            "multiple": {
                                "type": "boolean",
                                "description": 'Legacy alias for multiple_choice. Prefer type="multiple_choice".',
                            },
                            "custom": {
                                "type": "boolean",
                                "description": (
                                    "Whether the user may provide a free-form answer alongside listed options. "
                                    "Defaults to true for choice questions and is always enabled for freeform."
                                ),
                            },
                        },
                        "required": ["question", "header"],
                    },
                }
            },
            "required": ["questions"],
        },
    },
}


def is_textual_mime(mime_type: str) -> bool:
    lower = mime_type.strip().lower()
    return (
        lower.startswith("text/")
        or lower
        in (
            "image/svg+xml",
            "application/json",
            "application/xml",
            "application/javascript",
            "application/typescript",
            "application/x-javascript",
            "application/x-yaml",
            "application/yaml",
            "application/toml",
            "application/sql",
            "application/x-sh",
        )
        or lower.endswith("+json")
        or lower.endswith("+xml")
    )


def _strip_data_url_prefix(raw: str) -> str:
    trimmed = raw.strip()
    if ";base64," in trimmed:
        return trimmed.split(";base64,", 1)[1].strip()
    return trimmed


def _build_artifact_item(
    artifact_id: str,
    name: str,
    mime_type: str,
    text_content: str | None,
    raw_base64: str | None,
) -> dict[str, Any]:
    normalized_mime = mime_type.strip().lower()
    if is_textual_mime(normalized_mime):
        if text_content is not None:
            content = text_content
        elif raw_base64:
            raw_bytes = base64.b64decode(_strip_data_url_prefix(raw_base64), validate=True)
            content = raw_bytes.decode("utf-8")
        else:
            raise ValueError("artifact requires content or content_base64.")
        return {
            "artifactId": artifact_id,
            "name": name,
            "mimeType": normalized_mime,
            "content": content,
            "sizeBytes": len(content.encode("utf-8")),
        }

    if raw_base64:
        clean_b64 = _strip_data_url_prefix(raw_base64)
    elif text_content is not None:
        clean_b64 = base64.b64encode(text_content.encode("utf-8")).decode("ascii")
    else:
        raise ValueError("artifact requires content or content_base64.")

    decoded = base64.b64decode(clean_b64, validate=True)
    if normalized_mime.startswith("image/"):
        return {
            "artifactId": artifact_id,
            "name": name,
            "mimeType": normalized_mime,
            "dataUrl": f"data:{normalized_mime};base64,{clean_b64}",
            "sizeBytes": len(decoded),
        }
    return {
        "artifactId": artifact_id,
        "name": name,
        "mimeType": normalized_mime,
        "base64Data": clean_b64,
        "sizeBytes": len(decoded),
    }


def upsert_artifact(items: list[dict[str, Any]], artifact: dict[str, Any]) -> None:
    art_id = artifact.get("artifactId")
    for idx, existing in enumerate(items):
        if existing.get("artifactId") == art_id:
            items[idx] = copy.deepcopy(artifact)
            return
    items.append(copy.deepcopy(artifact))


def encode_artifact_extra(artifact: dict[str, Any]) -> dict[str, Any]:
    mime = str(artifact.get("mimeType") or "text/plain").lower()
    if isinstance(artifact.get("content"), str):
        content = artifact["content"]
        return {
            "type": "TEXT",
            "name": artifact["name"],
            "mimeType": artifact["mimeType"],
            "content": content,
            "size": artifact.get("sizeBytes") or len(content.encode("utf-8")),
            "artifactId": artifact["artifactId"],
            "presentation": "artifact",
        }
    if mime.startswith("image/"):
        data_url = artifact.get("dataUrl") or f"data:{mime};base64,{artifact.get('base64Data') or ''}"
        out: dict[str, Any] = {
            "type": "IMAGE",
            "name": artifact["name"],
            "mimeType": artifact["mimeType"],
            "base64Url": data_url,
            "artifactId": artifact["artifactId"],
            "presentation": "artifact",
        }
        if artifact.get("sizeBytes") is not None:
            out["size"] = artifact["sizeBytes"]
        return out
    kind = (
        "PDF"
        if mime == "application/pdf"
        else ("AUDIO" if mime.startswith("audio/") else ("VIDEO" if mime.startswith("video/") else "BINARY"))
    )
    out = {
        "type": kind,
        "name": artifact["name"],
        "mimeType": artifact["mimeType"],
        "base64Data": artifact.get("base64Data") or "",
        "artifactId": artifact["artifactId"],
        "presentation": "artifact",
    }
    if artifact.get("sizeBytes") is not None:
        out["size"] = artifact["sizeBytes"]
    return out


def parse_artifact_extra(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict) or item.get("presentation") != "artifact":
        return None
    raw_name = item.get("name")
    name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else "artifact"
    raw_type = str(item.get("type") or "").upper()
    raw_mime = item.get("mimeType") or item.get("mime_type")
    if isinstance(raw_mime, str) and raw_mime.strip():
        mime_type = raw_mime.strip().lower()
    elif raw_type == "PDF":
        mime_type = "application/pdf"
    elif raw_type == "IMAGE":
        mime_type = "image/png"
    elif raw_type == "AUDIO":
        mime_type = "audio/mpeg"
    elif raw_type == "VIDEO":
        mime_type = "video/mp4"
    else:
        mime_type = "text/plain"

    raw_id = item.get("artifactId") or item.get("artifact_id")
    artifact_id = (
        raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else f"artifact_{name}"
    )

    content = item.get("content") if isinstance(item.get("content"), str) else None
    raw_url = item.get("base64Url") or item.get("dataUrl")
    data_url = raw_url if isinstance(raw_url, str) and raw_url else None
    raw_b64 = item.get("base64Data") or item.get("base64_data")
    base64_data = raw_b64 if isinstance(raw_b64, str) and raw_b64 else None
    if content is None and data_url is None and base64_data is None:
        return None

    size = item.get("size") if isinstance(item.get("size"), int) else (
        item.get("sizeBytes") if isinstance(item.get("sizeBytes"), int) else (
            len(content.encode("utf-8")) if content is not None else None
        )
    )
    out: dict[str, Any] = {
        "artifactId": artifact_id,
        "name": name,
        "mimeType": mime_type,
    }
    if content is not None:
        out["content"] = content
    if data_url is not None:
        out["dataUrl"] = data_url
    if base64_data is not None:
        out["base64Data"] = base64_data
    if size is not None:
        out["sizeBytes"] = size
    return out


class ConversationArtifactStore:
    def __init__(self) -> None:
        self._artifacts: dict[str, dict[str, Any]] = {}

    @classmethod
    def from_path(cls, path: list[dict[str, Any]]) -> ConversationArtifactStore:
        store = cls()
        for node in path:
            for art in node.get("artifacts") or []:
                if isinstance(art, dict) and isinstance(art.get("artifactId"), str):
                    store._artifacts[art["artifactId"]] = copy.deepcopy(art)
            for tc in node.get("toolCalls") or []:
                art = tc.get("artifact") if isinstance(tc, dict) else None
                if isinstance(art, dict) and isinstance(art.get("artifactId"), str):
                    store._artifacts[art["artifactId"]] = copy.deepcopy(art)
        return store

    def create(self, args: dict[str, Any]) -> dict[str, Any]:
        name = args.get("name").strip() if isinstance(args.get("name"), str) else ""
        mime_type = args.get("mime_type").strip() if isinstance(args.get("mime_type"), str) else ""
        if not name:
            raise ValueError("artifact_create requires a non-empty name.")
        if not mime_type:
            raise ValueError("artifact_create requires a non-empty mime_type.")
        content = args.get("content") if isinstance(args.get("content"), str) else None
        raw_b64 = (
            args.get("content_base64").strip()
            if isinstance(args.get("content_base64"), str) and args.get("content_base64").strip()
            else None
        )
        if content is None and raw_b64 is None:
            raise ValueError("artifact_create requires content or content_base64.")
        artifact_id = f"artifact_{int(time.time() * 1000)}_{uuid.uuid4().hex[:6]}"
        item = _build_artifact_item(artifact_id, name, mime_type, content, raw_b64)
        self._artifacts[artifact_id] = copy.deepcopy(item)
        return item

    def edit(self, args: dict[str, Any]) -> dict[str, Any]:
        artifact_id = (
            args.get("artifact_id").strip() if isinstance(args.get("artifact_id"), str) else ""
        )
        if not artifact_id:
            raise ValueError("artifact_edit requires artifact_id.")
        existing = self._artifacts.get(artifact_id)
        if existing is None:
            raise ValueError(f"Artifact not found: {artifact_id}")
        name = (
            args.get("name").strip()
            if isinstance(args.get("name"), str) and args.get("name").strip()
            else existing["name"]
        )
        mime_type = (
            args.get("mime_type").strip()
            if isinstance(args.get("mime_type"), str) and args.get("mime_type").strip()
            else existing["mimeType"]
        )
        content = args.get("content") if isinstance(args.get("content"), str) else None
        raw_b64 = (
            args.get("content_base64").strip()
            if isinstance(args.get("content_base64"), str) and args.get("content_base64").strip()
            else None
        )
        if content is None and raw_b64 is None:
            content = existing.get("content")
            raw_b64 = existing.get("base64Data") or (
                _strip_data_url_prefix(existing["dataUrl"]) if existing.get("dataUrl") else None
            )
        item = _build_artifact_item(artifact_id, name, mime_type, content, raw_b64)
        self._artifacts[artifact_id] = copy.deepcopy(item)
        return item


def _normalize_question_type(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    norm = re.sub(r"[\s-]+", "_", raw.strip().lower())
    if norm in ("single", "single_choice", "radio"):
        return "single_choice"
    if norm in ("multiple", "multiple_choice", "multi", "checkbox", "checkboxes"):
        return "multiple_choice"
    if norm in ("freeform", "custom", "text", "type_your_own_answer"):
        return "freeform"
    return None


def parse_question_tool_arguments(args: dict[str, Any]) -> list[dict[str, Any]]:
    raw_questions = args.get("questions")
    if not isinstance(raw_questions, list):
        raise ValueError("question tool requires a questions array")

    normalized: list[dict[str, Any]] = []
    for item in raw_questions:
        if not isinstance(item, dict):
            continue
        question = item.get("question").strip() if isinstance(item.get("question"), str) else ""
        if not question:
            continue
        raw_header = item.get("header")
        header = raw_header.strip() if isinstance(raw_header, str) and raw_header.strip() else question
        options: list[dict[str, str]] = []
        if isinstance(item.get("options"), list):
            for opt in item["options"]:
                if not isinstance(opt, dict):
                    continue
                label = opt.get("label").strip() if isinstance(opt.get("label"), str) else ""
                if not label:
                    continue
                desc = (
                    opt.get("description").strip() if isinstance(opt.get("description"), str) else ""
                )
                options.append({"label": label, "description": desc})
        requested = _normalize_question_type(item.get("type"))
        derived = requested or ("multiple_choice" if item.get("multiple") is True else "single_choice")
        q_type = "freeform" if (not options or derived == "freeform") else derived
        normalized.append({
            "question": question,
            "header": header,
            "type": q_type,
            "options": [] if q_type == "freeform" else options,
            "multiple": q_type == "multiple_choice",
            "custom": True if q_type == "freeform" else (item.get("custom") is not False),
        })

    if not normalized:
        raise ValueError("question tool requires at least one valid question")
    return normalized


def format_question_tool_result(
    questions: list[dict[str, Any]], answers: list[list[str]]
) -> str:
    parts: list[str] = []
    for idx, q in enumerate(questions):
        vals = answers[idx] if idx < len(answers) and isinstance(answers[idx], list) else []
        cleaned = ", ".join(str(v).strip() for v in vals if str(v).strip())
        parts.append(f'"{q["question"]}"="{cleaned}"')
    joined = ", ".join(parts)
    return (
        f"User has answered your questions: {joined}. "
        "You can now continue with the user's answers in mind."
    )
