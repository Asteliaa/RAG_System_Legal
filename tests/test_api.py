import json

import pytest
from fastapi.testclient import TestClient

from compliance_assistant.api.app import app
from compliance_assistant.worker import process_one


@pytest.fixture
def client(seeded):
    return TestClient(app)


def _auth(client, tenant="acme-bank", role="analyst"):
    tok = client.post(
        "/auth/token", json={"user": f"{role}@{tenant}", "tenant_id": tenant, "role": role}
    ).json()["access_token"]
    return {"Authorization": f"Bearer {tok}"}


def test_requires_token(client):
    assert client.post("/qa", json={"question": "hello there"}).status_code == 401
    bad = {"Authorization": "Bearer nope"}
    assert client.post("/qa", json={"question": "hello there"}, headers=bad).status_code == 401


def test_qa_json(client):
    r = client.post(
        "/qa",
        json={"question": "How often must the ICT risk management framework be reviewed?"},
        headers=_auth(client),
    )
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "verified" and body["citations"]


def test_qa_stream_is_sse(client):
    with client.stream(
        "POST",
        "/qa/stream",
        json={"question": "What must the digital operational resilience strategy include?"},
        headers=_auth(client),
    ) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        raw = "".join(r.iter_text())
    events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: ")]
    assert events[-1]["type"] == "final"
    assert any(e["type"] == "token" for e in events)


def test_viewer_cannot_start_gap_analysis(client):
    r = client.post(
        "/gap-analyses", json={"celex": "32022R2554"}, headers=_auth(client, role="viewer")
    )
    assert r.status_code == 403


def test_gap_analysis_lifecycle_and_tenant_isolation(client, seeded):
    h = _auth(client)
    job = client.post(
        "/gap-analyses", json={"celex": "32022R2554", "articles": ["12"]}, headers=h
    ).json()
    assert job["status"] == "pending"
    # another tenant cannot see the job
    assert (
        client.get(f"/gap-analyses/{job['id']}", headers=_auth(client, "nordic-pay")).status_code
        == 404
    )
    # decision before review is a conflict
    r = client.post(f"/gap-analyses/{job['id']}/decision", json={"decision": "approve"}, headers=h)
    assert r.status_code == 409

    process_one(seeded)
    got = client.get(f"/gap-analyses/{job['id']}", headers=h).json()
    assert got["status"] == "awaiting_review" and got["assessments"]

    r = client.post(
        f"/gap-analyses/{job['id']}/decision",
        json={"decision": "reject", "comment": "redo"},
        headers=h,
    )
    assert r.json()["status"] == "resume_requested"
    process_one(seeded)
    assert client.get(f"/gap-analyses/{job['id']}", headers=h).json()["status"] == "rejected"


def test_policy_upload_is_tenant_scoped(client):
    h = _auth(client, "new-tenant")
    md = b"# Vendor Policy\n\n## 1. Exit\nWe keep exit strategies for critical ICT services.\n"
    r = client.post("/policies", files={"file": ("vendor.md", md, "text/markdown")}, headers=h)
    assert r.status_code == 201 and r.json()["sections"] == 1
    assert [p["title"] for p in client.get("/policies", headers=h).json()] == ["Vendor Policy"]
    assert "Vendor Policy" not in [
        p["title"] for p in client.get("/policies", headers=_auth(client)).json()
    ]


def test_provision_lookup(client):
    h = _auth(client)
    p = client.get("/acts/32022R2554/provisions/art_19", headers=h).json()
    assert p["citation"] == "DORA Art. 19" and "art_19.4" in p["paragraphs"]
    assert client.get("/acts/32022R2554/provisions/art_999", headers=h).status_code == 404
