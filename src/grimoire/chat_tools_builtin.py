"""Built-in artifact (`artifact_create`, `artifact_edit`), inline HTML visual
(`html_render`), and clarifying `question` tools for Grimoire's durable server-side
chat runs.

Matches the exact schemas, normalization, and `message.extra` persistence format used by
desktop `Chat.app` (`crates/chat-runtime/src/{artifacts,question}.rs`) and web fallback
(`src/lib/{artifacts,htmlRender,question}.ts`).
"""

from __future__ import annotations

import base64
import copy
import math
import re
import time
import uuid
from typing import Any

ARTIFACT_CREATE_TOOL_NAME = "artifact_create"
ARTIFACT_EDIT_TOOL_NAME = "artifact_edit"
HTML_RENDER_TOOL_NAME = "html_render"
QUESTION_TOOL_NAME = "question"

HTML_RENDER_MIN_HEIGHT = 80
HTML_RENDER_MAX_HEIGHT = 2000
HTML_RENDER_DEFAULT_HEIGHT = 360
HTML_RENDER_MAX_FIT_HEIGHT = 20_000
HTML_RENDER_MAX_TITLE_LENGTH = 200
HTML_RENDER_MAX_HTML_LENGTH = 512_000


def is_artifact_tool(name: str) -> bool:
    return name in (ARTIFACT_CREATE_TOOL_NAME, ARTIFACT_EDIT_TOOL_NAME)


def is_html_render_tool(name: str) -> bool:
    return name == HTML_RENDER_TOOL_NAME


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

HTML_RENDER_TOOL_DEFINITION: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": HTML_RENDER_TOOL_NAME,
        "description": (
            "Show an interactive HTML visual (chart, diagram, comparison, simulator, mockup, or widget) "
            "inline in this chat thread right where you call it — either above your reply or interleaved "
            "between text sections (you can call html_render multiple times in one turn for "
            "text-visual-text-visual layouts). Do not announce or restate what the visual already shows. "
            "Frame width matches the reply column (720px desktop, ~360px phones) "
            "on the thread background and auto-fits height up to 20000px. Leave html, body, and the "
            "outer element with no background color, outer card, border, banner title, or side padding; "
            "an overridable 8px html gutter is added for focus rings and shadows. Use fluid widths within "
            "it; a box that needs its own background gets 16px padding and var(--radius) corners; give "
            "charts fixed pixel heights. Let content set height — never use vh/svh/lvh/dvh/vb/vmax units "
            "or height:100% on html or body (rejected or loops). Use theme CSS variables on :root instead "
            "of fixed colors: --background, --foreground, --muted, --muted-foreground, --card, "
            "--card-foreground, --popover, --popover-foreground, --secondary, --secondary-foreground, "
            "--border, --input, --ring, --primary, --primary-foreground, --accent, --accent-foreground, "
            "--accent-surface, --accent-surface-foreground, --destructive, --destructive-foreground, "
            "--destructive-surface, --warning, --warning-foreground, --warning-surface, --success, "
            "--success-foreground, --info, --info-foreground, --code-background, --code-foreground, "
            "--chart-1 to --chart-6, --radius, --font-sans, --font-mono. The base sheet sets background, "
            "text, and font. Public HTTPS CDN libraries (e.g. Chart.js, D3, Mermaid) are allowed; "
            "fetch/XHR is blocked."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "html": {
                    "type": "string",
                    "description": (
                        "Self-contained HTML document or fragment with inline <style> and <script> "
                        "(or public HTTPS CDN assets), up to 512000 characters."
                    ),
                },
                "title": {
                    "type": "string",
                    "description": "Concise title for the visual (1 to 200 characters).",
                },
                "height": {
                    "type": "integer",
                    "description": (
                        f"Initial frame height in CSS pixels ({HTML_RENDER_MIN_HEIGHT} to "
                        f"{HTML_RENDER_MAX_HEIGHT}, default {HTML_RENDER_DEFAULT_HEIGHT}). "
                        "The live frame auto-resizes to fit content."
                    ),
                },
            },
            "required": ["html", "title"],
        },
    },
}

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


_HTML_CSS_SOURCE_RE = re.compile(
    r'<!--(?:-?>|[\s\S]*?(?:--!?>|$))'
    r'|<script(?=[\s/>])((?:=\s*(?:"[^"]*(?:"|$)|\'[^\']*(?:\'|$)|[^\s>]*)|[^>])*)(?:>|$)([\s\S]*?)(?:</script\s*>|$)'
    r'|<style(?=[\s/>])[^>]*(?:>|$)([\s\S]*?)(?:</style\s*>|$)'
    r'|<[a-z]((?:=\s*(?:"[^"]*(?:"|$)|\'[^\']*(?:\'|$)|[^\s>]*)|[^>])*)',
    re.IGNORECASE,
)
_TAG_STYLE_RE = re.compile(
    r'\sstyle\s*=\s*(?:"([^"]*)(?:"|$)|\'([^\']*)(?:\'|$)|([^\s>]+))'
    r'|=\s*(?:"[^"]*(?:"|$)|\'[^\']*(?:\'|$)|[^\s>]*)',
    re.IGNORECASE,
)
_SCRIPT_STYLE_RE = re.compile(
    r'<!--[\s\S]*?(?:-->|$)'
    r'|<style(?=[\s/>])[^>]*(?:>|$)([\s\S]*?)(?:</style\s*>|$)'
    r'|\sstyle\s*=\s*(?:"([^"]*)(?:"|$)|\'([^\']*)(?:\'|$)|([^\s>]+))',
    re.IGNORECASE,
)
_VIEWPORT_HEIGHT_UNIT_SRC = (
    r"(?<![\w.+/\\-])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?[sld]?v(?:h|b|max)(?![\w-])"
)
_VIEWPORT_HEIGHT_UNIT_RE = re.compile(_VIEWPORT_HEIGHT_UNIT_SRC, re.IGNORECASE)
_CSS_VIEWPORT_HEIGHT_UNIT_RE = re.compile(
    r'\\[\s\S]'
    r'|url\((?!\s*["\'])[^)]*\)?'
    r'|/\*[\s\S]*?(?:\*/|$)'
    r'|"(?:\\(?:\r\n|[\s\S])|[^"\\\r\n\f])*"?'
    r"|'(?:\\(?:\r\n|[\s\S])|[^'\\\r\n\f])*'?"
    rf"|({_VIEWPORT_HEIGHT_UNIT_SRC})",
    re.IGNORECASE,
)


def find_html_viewport_height_unit(html: str) -> str | None:
    """Detect viewport-height CSS units (`vh`, `svh`, `lvh`, `dvh`, `vb`, `vmax`)
    in `<style>`, `style=...`, and `<script>` blocks while ignoring comments,
    CSS strings, and base64 runs."""
    for match in _HTML_CSS_SOURCE_RE.finditer(html):
        script_tag, script, sheet, tag = match.group(1), match.group(2), match.group(3), match.group(4)
        if script is not None:
            for source, pattern in ((script_tag or "", _TAG_STYLE_RE), (script, _SCRIPT_STYLE_RE)):
                for sub in pattern.finditer(source):
                    for group in sub.groups():
                        if group:
                            found = _VIEWPORT_HEIGHT_UNIT_RE.search(group)
                            if found:
                                return found.group(0)
        elif tag is not None:
            for sub in _TAG_STYLE_RE.finditer(tag):
                for group in sub.groups():
                    if group:
                        found = _VIEWPORT_HEIGHT_UNIT_RE.search(group)
                        if found:
                            return found.group(0)
        elif sheet is not None:
            for sub in _CSS_VIEWPORT_HEIGHT_UNIT_RE.finditer(sheet):
                if sub.group(1):
                    return sub.group(1)
    return None


def clamp_html_render_height(raw_height: Any) -> int:
    if isinstance(raw_height, bool) or not isinstance(raw_height, (int, float)):
        return HTML_RENDER_DEFAULT_HEIGHT
    if not math.isfinite(raw_height):
        return HTML_RENDER_DEFAULT_HEIGHT
    return min(HTML_RENDER_MAX_HEIGHT, max(HTML_RENDER_MIN_HEIGHT, round(raw_height)))


def validate_html_render_arguments(args: dict[str, Any]) -> dict[str, Any]:
    html = args.get("html") if isinstance(args.get("html"), str) else ""
    if not html.strip():
        raise ValueError("html_render requires a non-empty html string.")
    if len(html) > HTML_RENDER_MAX_HTML_LENGTH:
        raise ValueError(
            f"html_render html is too large ({len(html)} chars; max {HTML_RENDER_MAX_HTML_LENGTH})."
        )
    raw_title = args.get("title") if isinstance(args.get("title"), str) else ""
    title = raw_title.strip()[:HTML_RENDER_MAX_TITLE_LENGTH].strip()
    if not title:
        raise ValueError("html_render requires a non-empty title.")
    bad_unit = find_html_viewport_height_unit(html)
    if bad_unit is not None:
        raise ValueError(
            f"The page uses a viewport height unit ({bad_unit}). The frame grows to fit the page, "
            "so a size that follows the viewport makes it grow again and again. Let content set "
            "the height, or use fixed pixel heights."
        )
    height = clamp_html_render_height(args.get("height"))
    return {
        "html": html,
        "title": title,
        "height": height,
    }


def format_html_render_tool_result(title: str) -> str:
    return (
        f'Rendered inline HTML visual "{title}" at this point in your reply. '
        "Don't mention or describe the page; continue naturally with any follow-up explanation or additional visuals."
    )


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
