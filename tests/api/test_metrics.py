"""GET /metrics. Os contadores são globais, por isso compara-se o antes e o depois."""

import sqlite3

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from flight_delay.serving import app as app_module
from flight_delay.serving import storage
from flight_delay.serving.app import app, state

FLIGHT = {
    "FL_DATE": "2025-05-15", "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "DEST": "LAX",
    "CRS_DEP_TIME": 830, "CRS_ARR_TIME": 1145, "CRS_ELAPSED_TIME": 375, "DISTANCE": 2475,
}
CLASSIFY = {"request_id": "m1", "mode": "live", "instances": [FLIGHT, FLIGHT]}


@pytest.fixture
def client():
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def value(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_metrics_page_shows_the_loaded_model(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert 'model_info{model_uri="dummy"} 1.0' in response.text


def test_classify_counts_request_time_and_classes_by_mode(client):
    requests = value("api_requests_total", endpoint="/classify", status="200")
    timed = value("api_request_seconds_count", endpoint="/classify")
    live = value("flights_predicted_total", mode="live", prediction="on_time")
    sandbox = value("flights_predicted_total", mode="sandbox", prediction="on_time")

    client.post("/classify", json=CLASSIFY)

    assert value("api_requests_total", endpoint="/classify", status="200") == requests + 1
    assert value("api_request_seconds_count", endpoint="/classify") == timed + 1
    assert value("flights_predicted_total", mode="live", prediction="on_time") == live + 2
    assert value("flights_predicted_total", mode="sandbox", prediction="on_time") == sandbox


def test_labels_are_counted_by_class(client):
    severe = value("flights_labelled_total", mode="sandbox", label="severe_delay")
    body = {"request_id": "m1", "mode": "sandbox", "labels": ["severe_delay"], "outcomes": [{}]}
    assert client.post("/labels", json=body).status_code == 200
    assert value("flights_labelled_total", mode="sandbox", label="severe_delay") == severe + 1


def test_invalid_request_is_counted_as_422(client):
    before = value("api_requests_total", endpoint="/classify", status="422")
    client.post("/classify", json={})
    assert value("api_requests_total", endpoint="/classify", status="422") == before + 1


@pytest.mark.parametrize("break_it", ["model", "unhandled"])
def test_errors_are_counted_as_500(client, monkeypatch, break_it):
    def boom(*args, **kwargs):
        raise RuntimeError("x")

    if break_it == "model":
        monkeypatch.setitem(state, "model", type("Boom", (), {"predict": boom})())
    else:
        monkeypatch.setattr("flight_delay.serving.app.save_predictions", boom)
    before = value("api_requests_total", endpoint="/classify", status="500")
    assert client.post("/classify", json=CLASSIFY).status_code == 500
    assert value("api_requests_total", endpoint="/classify", status="500") == before + 1


def test_error_series_exist_before_the_first_error(client):
    # sem a série a 0, o alerta de erros não via o primeiro 500
    assert 'api_requests_total{endpoint="/labels",status="500"}' in client.get("/metrics").text


def test_other_paths_do_not_create_series(client):
    client.get("/qualquer-coisa")
    assert "qualquer-coisa" not in client.get("/metrics").text


def test_storage_error_is_counted(client, monkeypatch, tmp_path):
    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("disco cheio")

    monkeypatch.setattr(storage, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(storage.sqlite3, "connect", broken)
    monkeypatch.setattr(app_module, "USE_HISTORY", True)  # com False só falha a gravação
    before = value("storage_errors_total")
    assert client.post("/classify", json=CLASSIFY).status_code == 200
    assert value("storage_errors_total") == before + 2  # ler o histórico e gravar
