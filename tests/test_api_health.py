"""smoke test: /health should be reachable without keys.

we monkeypatch the openai/pinecone init functions so importing the api
module doesn't require real API keys at test time.
"""
import importlib
import sys


def test_health_ok(monkeypatch):
    # stub out the init functions BEFORE importing src.api.main
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("PINECONE_API_KEY", "test")
    monkeypatch.setenv("PINECONE_ENV", "test")

    # avoid actually pinging openai/pinecone on import
    import src.openai_client as oc
    import src.pinecone_client as pc
    monkeypatch.setattr(oc, "init_openai", lambda: None)
    monkeypatch.setattr(pc, "init_pinecone", lambda: None)

    # reimport to pick up the patched inits
    if "src.api.main" in sys.modules:
        del sys.modules["src.api.main"]
    api = importlib.import_module("src.api.main")

    from fastapi.testclient import TestClient
    client = TestClient(api.app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
