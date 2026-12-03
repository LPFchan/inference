"""Tests for live web-bundle manifest/archive endpoints."""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from grimoire import config
from grimoire.routes import web_bundle


def _make_client(monkeypatch, webui_dir: Path) -> TestClient:
    monkeypatch.setattr(config, "WEBUI_DIR", str(webui_dir))
    monkeypatch.setattr(web_bundle, "_cached_snapshot", None)
    monkeypatch.setattr(web_bundle, "require_api", lambda request: ("user_1", "hash_1"))
    app = FastAPI()
    app.include_router(web_bundle.router)
    return TestClient(app)


def test_web_bundle_manifest_archive_and_invalidation(tmp_path: Path, monkeypatch):
    (tmp_path / "index.html").write_text("<html>v1</html>", encoding="utf-8")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "app.js").write_text("console.log('v1');", encoding="utf-8")
    (tmp_path / ".hidden").write_text("ignore me", encoding="utf-8")

    client = _make_client(monkeypatch, tmp_path)

    m1 = client.get("/web-bundle/manifest.json")
    assert m1.status_code == 200
    body1 = m1.json()
    assert body1["fileCount"] == 2
    assert len(body1["sha256"]) == 64

    a1 = client.get("/web-bundle/archive.tar.gz")
    assert a1.status_code == 200
    assert a1.headers["x-bundle-sha256"] == body1["sha256"]
    assert hashlib.sha256(a1.content).hexdigest() == body1["sha256"]
    assert len(a1.content) == body1["size"]

    with tarfile.open(fileobj=io.BytesIO(a1.content), mode="r:gz") as tf:
        names = sorted(tf.getnames())
        assert names == ["assets/app.js", "index.html"]
        assert tf.extractfile("index.html").read() == b"<html>v1</html>"

    # Mutate a file -> digest invalidates and updates automatically.
    (tmp_path / "assets" / "app.js").write_text("console.log('v2-updated');", encoding="utf-8")
    m2 = client.get("/web-bundle/manifest.json")
    assert m2.status_code == 200
    body2 = m2.json()
    assert body2["sha256"] != body1["sha256"]

    a2 = client.get("/web-bundle/archive.tar.gz")
    assert a2.status_code == 200
    assert hashlib.sha256(a2.content).hexdigest() == body2["sha256"]


def test_web_bundle_404_when_index_missing(tmp_path: Path, monkeypatch):
    (tmp_path / "other.txt").write_text("no index", encoding="utf-8")
    client = _make_client(monkeypatch, tmp_path)
    assert client.get("/web-bundle/manifest.json").status_code == 404
    assert client.get("/web-bundle/archive.tar.gz").status_code == 404
