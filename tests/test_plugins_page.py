"""Regression tests for the standalone /plugins page (valid JS, no SyntaxWarning, XSS-safe)."""

import json
import py_compile
import re
import shutil
import subprocess
import warnings
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from grimoire.routes.plugins import PLUGINS_HTML, router

ROOT = Path(__file__).resolve().parents[1]
PLUGINS_PY = ROOT / "src" / "grimoire" / "routes" / "plugins.py"


def _extract_script(html: str) -> str:
    match = re.search(r"<script>(.*?)</script>", html, flags=re.DOTALL)
    assert match is not None, "Expected <script> block in /plugins HTML"
    return match.group(1)


def test_plugins_module_compiles_without_syntax_warning(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        py_compile.compile(str(PLUGINS_PY), cfile=str(tmp_path / "plugins.pyc"), doraise=True)


def test_plugins_route_serves_xss_safe_valid_script():
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)

    resp = client.get("/plugins")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert resp.text == PLUGINS_HTML

    script = _extract_script(resp.text)
    assert "innerHTML" not in script
    assert r"\`" not in script
    assert r"\$" not in script
    assert "textContent" in script

    node = shutil.which("node")
    if node is None:
        return

    # Syntax-check the inline script directly with Node.
    syntax = subprocess.run([node, "--check"], input=script, text=True, capture_output=True)
    assert syntax.returncode == 0, syntax.stderr

    # Execute the inline script against a minimal DOM harness with hostile XSS payloads.
    xss_payload = [
        {
            "key": "<script>alert('k')</script>",
            "name": "<img src=x onerror=alert(1)>",
            "description": "<b>desc</b>",
            "enabled": True,
        }
    ]
    harness = f"""
const nodes = [];
class El {{
  constructor(tag) {{
    this.tag = tag;
    this.className = '';
    this.textContent = '';
    this.children = [];
  }}
  append(...kids) {{ this.children.push(...kids); }}
  replaceChildren(...kids) {{ this.children = kids; }}
  set innerHTML(_) {{ throw new Error('innerHTML must never be used'); }}
}}
const grid = new El('div');
globalThis.document = {{
  getElementById: (id) => (id === 'plugin-grid' ? grid : null),
  createElement: (tag) => {{ const e = new El(tag); nodes.push(e); return e; }},
}};
globalThis.fetch = async () => ({{
  ok: true,
  json: async () => ({json.dumps(xss_payload)}),
}});
{script}
setTimeout(() => {{
  console.log(JSON.stringify(grid.children));
}}, 10);
"""
    run = subprocess.run([node, "-e", harness], text=True, capture_output=True, check=True)
    rendered = json.loads(run.stdout)
    assert len(rendered) == 1
    card = rendered[0]
    assert card["className"] == "card"
    header, desc, key = card["children"]
    name_el, badge_el = header["children"]
    assert name_el["textContent"] == xss_payload[0]["name"]
    assert badge_el["textContent"] == "Active"
    assert desc["textContent"] == xss_payload[0]["description"]
    assert key["textContent"] == xss_payload[0]["key"]
