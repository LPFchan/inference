"""A non-administrator's load that would push another model out is a 409."""

import pytest
from fastapi.testclient import TestClient

from grimoire import config, entrypoint
from grimoire.model_manager import LoadRefused


USER = {
    config.INTERNAL_AUTH_SUB_HEADER: "regular-user",
    config.INTERNAL_AUTH_ROLE_HEADER: "user",
}


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/responses"])
def test_public_routes_answer_a_refused_load_with_409(path):
    seen = []

    class FakeRegistry:
        def resolve(self, name):
            return name

        def get(self, _name):
            return {}

    class FakeManager:
        def pick_replica(self, model_name, *_args, **_kwargs):
            return model_name

        async def start_replica(self, model, _replica=None, *, evict=True):
            seen.append(evict)
            raise LoadRefused("Loading 'cold' would unload warm; only an administrator can do that")

    app = entrypoint.create_app(registry=FakeRegistry(), manager=FakeManager())
    response = TestClient(app).post(path, json={"model": "cold", "messages": []}, headers=USER)

    assert response.status_code == 409
    assert "only an administrator" in response.json()["detail"]
    assert seen == [False]
