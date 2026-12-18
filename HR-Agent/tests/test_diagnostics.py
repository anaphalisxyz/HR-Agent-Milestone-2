from src.diagnostics import sanitize_diagnostics


def test_request_diagnostics(client):

    headers = {"Authorization": "Bearer token-alya"}

    response = client.post(
        "/api/v1/chat",
        headers=headers,
        json={"message": "Berapa jatah cuti tahunan?"},
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["outcome"] == "answered"

    trace = client.get(
        f"/api/v1/traces/{payload['trace_id']}",
        headers=headers,
    ).json()

    diagnostics = trace["diagnostics"]

    assert diagnostics["model_calls"] >= 1
    assert diagnostics["model_latency_ms"] >= 0

    retrieval = diagnostics["retrievals"][0]

    assert retrieval["status"] == "ok"
    assert retrieval["cache_status"] == "disabled"

    assert retrieval["selected"][0]["document_id"] == "HR-LEAVE-001"


def test_diagnostics_allowlist():

    unsafe = {
        "message": "private message",
        "api_key": "secret",
        "retrievals": [
            {
                "query": "private query",
                "embedding": [1, 2, 3],
                "status": "ok",
            }
        ],
    }

    safe = sanitize_diagnostics(unsafe)

    assert "message" not in safe
    assert "api_key" not in safe
    assert "query" not in safe["retrievals"][0]
    assert "embedding" not in safe["retrievals"][0]
