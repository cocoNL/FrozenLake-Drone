"""Offline HTTP API integration tests for the local GCS web server."""

from __future__ import annotations

import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from frozenlake_drone.ui import create_server


def _http_json(base_url: str, path: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


@pytest.fixture()
def gcs_url():
    server, _ctrl = create_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{port}"
    server.shutdown()
    server.server_close()
    t.join(timeout=2)


def test_catalog_and_step_and_fault_recovery_via_http(gcs_url: str):
    code, cat = _http_json(gcs_url, "/api/catalog")
    assert code == 200
    assert any(m["name"] == "4x4_standard" for m in cat["maps"])
    assert any(m["name"] == "8x8_standard" for m in cat["maps"])

    # Load 4x4 deterministic mission
    code, state = _http_json(
        gcs_url,
        "/api/mission/load",
        method="POST",
        body={"map_name": "4x4_standard", "model_id": "auto", "mode": "deterministic", "seed": 42},
    )
    assert code == 200
    assert state["snapshot"]["backend"] == "mock"
    assert state["snapshot"]["current_pos"] == [0, 0]

    # Step once normally
    code, state = _http_json(gcs_url, "/api/mission/step", method="POST", body={})
    assert code == 200
    assert state["snapshot"]["step_count"] == 1

    # Inject timeout fault on next step -> must pause with position_uncertain=True
    code, state = _http_json(
        gcs_url,
        "/api/mission/inject_fault",
        method="POST",
        body={"fault_type": "timeout"},
    )
    assert code == 200
    assert state["pending_fault"]["fault_type"] == "timeout"

    code, state = _http_json(gcs_url, "/api/mission/step", method="POST", body={})
    assert code == 200
    snap = state["snapshot"]
    assert snap["outcome"] == "paused"
    assert snap["position_uncertain"] is True
    exp_r, exp_c = snap["pending_expected_pos"]

    # Operator confirms position -> resumes cleanly
    code, state = _http_json(
        gcs_url,
        "/api/mission/confirm_position",
        method="POST",
        body={"row": exp_r, "col": exp_c, "note": "HTTP test confirmed"},
    )
    assert code == 200
    assert state["snapshot"]["outcome"] == "running"
    assert state["snapshot"]["position_source"] == "operator_confirmed"

    # Abort safely
    code, state = _http_json(gcs_url, "/api/mission/abort", method="POST", body={"reason": "test stop"})
    assert code == 200
    assert state["snapshot"]["outcome"] == "aborted"
    assert state["snapshot"]["in_air"] is False
