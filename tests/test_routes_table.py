"""Tests for the manager->proxy shared route table."""

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from grimoire.proxy.routes_table import publish, RouteTableReader


class RouteTableTests(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "routes.json")

    def test_publish_and_reload_updates_replicas(self):
        publish({"emb": {"status": "loaded", "replicas": [{"port": 8011, "backend_model_id": "emb"}]}}, path=self.path)
        r = RouteTableReader(self.path)
        self.assertEqual([x["port"] for x in r.replicas("emb")], [8011])
        time.sleep(0.01)
        publish({"emb": {"status": "loaded", "replicas": [
            {"port": 8011, "backend_model_id": "emb"}, {"port": 8001, "backend_model_id": "emb"}]}}, path=self.path)
        self.assertEqual([x["port"] for x in r.replicas("emb")], [8011, 8001])

    def test_unknown_loading_or_missing_returns_empty(self):
        self.assertEqual(RouteTableReader(self.path + ".missing").replicas("emb"), [])
        publish({"emb": {"status": "loading", "replicas": [{"port": 8011, "backend_model_id": "emb"}]}}, path=self.path)
        r = RouteTableReader(self.path)
        self.assertEqual(r.replicas("emb"), [])
        self.assertEqual(r.replicas("nope"), [])


if __name__ == "__main__":
    unittest.main()
