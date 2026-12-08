"""Gravação de previsões e labels no volume (pasta temporária nos testes)."""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from flight_delay.serving import storage
from flight_delay.serving.app import app

FLIGHT = {
    "FL_DATE": "2025-05-15", "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "DEST": "LAX",
    "CRS_DEP_TIME": 830, "CRS_ARR_TIME": 1145, "CRS_ELAPSED_TIME": 375, "DISTANCE": 2475,
}
CLASSIFY = {"request_id": "r1", "mode": "live", "instances": [FLIGHT, FLIGHT]}
LABELS = {
    "request_id": "r1", "mode": "live", "labels": ["on_time", "severe_delay"],
    "outcomes": [{"ARR_DELAY": -11.0}, {"ARR_DELAY": 88.0}],
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "DATA_DIR", str(tmp_path))
    with TestClient(app) as c:
        yield c


def query(tmp_path, sql):
    db = sqlite3.connect(tmp_path / "monitoring.db")
    rows = db.execute(sql).fetchall()
    db.close()
    return rows


def test_predictions_and_labels_can_be_joined(client, tmp_path):
    assert client.post("/classify", json=CLASSIFY).status_code == 200
    assert client.post("/labels", json=LABELS).status_code == 200
    rows = query(tmp_path, """
        SELECT position, json_extract(flight, '$.OP_UNIQUE_CARRIER'), prediction, label
        FROM predictions JOIN labels USING (request_id, position) ORDER BY position""")
    assert rows == [(0, "AA", "on_time", "on_time"), (1, "AA", "on_time", "severe_delay")]


def test_repeated_request_is_not_duplicated(client, tmp_path):
    client.post("/classify", json=CLASSIFY)
    client.post("/classify", json=CLASSIFY)
    assert query(tmp_path, "SELECT COUNT(*) FROM predictions") == [(2,)]


def test_request_without_id_is_not_saved(client, tmp_path):
    # é o caso do smoke test do CI e do deploy
    assert client.post("/classify", json={"instances": [FLIGHT]}).status_code == 200
    assert not (tmp_path / "monitoring.db").exists()


def test_without_volume_nothing_is_saved(client, monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "DATA_DIR", str(tmp_path / "nao_existe"))
    assert client.post("/classify", json=CLASSIFY).status_code == 200


def test_saves_while_another_process_reads(client, tmp_path):
    client.post("/classify", json=CLASSIFY)
    # abre como o exportador (só leitura) e fica a meio de uma leitura
    uri = (tmp_path / "monitoring.db").as_uri() + "?mode=ro"
    reader = sqlite3.connect(uri, uri=True, isolation_level=None)
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM predictions").fetchall()
    client.post("/classify", json=CLASSIFY | {"request_id": "r2"})
    reader.close()
    assert query(tmp_path, "SELECT COUNT(*) FROM predictions") == [(4,)]


def test_storage_error_does_not_break_the_answer(client, monkeypatch):
    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("disco cheio")

    monkeypatch.setattr(storage.sqlite3, "connect", broken)
    assert client.post("/classify", json=CLASSIFY).status_code == 200
    assert client.post("/labels", json=LABELS).status_code == 200
