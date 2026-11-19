"""The HTTP service on the demo corpus with the rule-based stub: identity header, confirmation, memory, audit."""
import pytest
from fastapi.testclient import TestClient

from wpa.api import create_app
from wpa.app import Assistant
from wpa.llm import StubLLM

BOOK = "Schedule a 30 minute meeting with bob on 2026-12-03 at 3 pm about the release sync"


@pytest.fixture
def client(demo_index, workspace):
    return TestClient(create_app(Assistant(demo_index, StubLLM(), workspace=workspace)))


def H(user):
    return {"X-User-Id": user}


def test_health_and_identity_header(client):
    assert client.get("/health").json()["model"] == "rules-stub"
    assert client.post("/v1/ask", json={"question": "When does the on-call rotation change?"}).status_code == 422
    assert client.post("/v1/ask", json={"question": "When?x"}, headers=H("Alice!")).status_code == 400
    r = client.post("/v1/ask", json={"question": "When does the on-call rotation change?"}, headers=H("alice"))
    assert r.status_code == 200 and r.json()["status"] == "answered" and r.json()["citations"]
    assert r.headers["X-Content-Type-Options"] == "nosniff" and "default-src 'none'" in r.headers["Content-Security-Policy"]


def test_write_needs_the_same_user_to_confirm(client):
    r = client.post("/v1/chat", json={"session_id": "s1", "message": BOOK}, headers=H("alice")).json()
    assert r["status"] == "needs_confirmation"
    action = r["pending_action"]["id"]
    assert [a["id"] for a in client.get("/v1/actions", headers=H("alice")).json()] == [action]
    assert client.get("/v1/actions", headers=H("bob")).json() == []
    assert client.post(f"/v1/actions/{action}/confirm", headers=H("bob")).status_code == 403
    done = client.post(f"/v1/actions/{action}/confirm", headers=H("alice")).json()
    assert done["status"] == "executed" and client.get("/v1/actions", headers=H("alice")).json() == []
    events = [e["event"] for e in client.get("/v1/audit", headers=H("alice")).json()]
    assert events[-3:] == ["proposed", "confirmed", "executed"]
    assert [e["event"] for e in client.get("/v1/audit", headers=H("bob")).json()] == ["denied"]
    assert client.get("/v1/audit/verify").json() == {"intact": True, "first_bad_entry": None}


def test_memory_is_listed_and_deleted_per_user(client):
    client.post("/v1/chat", json={"session_id": "s", "message": "Remember that I like tea"}, headers=H("alice"))
    items = client.get("/v1/memory", headers=H("alice")).json()
    assert [i["text"] for i in items] == ["I like tea"] and client.get("/v1/memory", headers=H("bob")).json() == []
    assert client.delete(f"/v1/memory/{items[0]['id']}", headers=H("bob")).status_code == 404
    assert client.delete(f"/v1/memory/{items[0]['id']}", headers=H("alice")).json() == {"deleted": 1}
    assert client.get("/v1/memory", headers=H("alice")).json() == []
    assert client.delete("/v1/memory", headers=H("alice")).json() == {"deleted": 0}


def test_digest_metrics_and_monitor(client, demo_messages):
    thread = demo_messages[0].thread
    assert client.get(f"/v1/threads/{thread}/digest", headers=H("alice")).json()["status"] == "ok"
    assert client.get("/v1/threads/tnope/digest", headers=H("alice")).status_code == 404
    live = client.get("/metrics/summary").json()["live"]
    assert live["models"]["rules-stub"]["calls"] >= 1 and live["operations"]["digest"]["calls"] == 1
    page = client.get("/monitor/")
    assert page.status_code == 200 and "<title>Assistant monitor</title>" in page.text
    assert "script-src 'self' 'unsafe-inline'" in page.headers["Content-Security-Policy"]
    assert client.get("/monitor/data.js").status_code == 200
