"""Histórico do live em memória (serving/history_cache.py)."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

# Sem o airportsdata (usado pelo features/history.py) estes testes são ignorados.
pytest.importorskip("airportsdata")

from flight_delay.features.history import compute_history, history_queries  # noqa: E402
from flight_delay.serving import app as app_module  # noqa: E402
from flight_delay.serving import history_cache, storage  # noqa: E402
from flight_delay.serving.app import app, state  # noqa: E402

FLIGHT = {
    "FL_DATE": "2025-05-15", "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "DEST": "LAX",
    "CRS_DEP_TIME": 830, "CRS_ARR_TIME": 1145, "CRS_ELAPSED_TIME": 375, "DISTANCE": 2475,
    "ORIGIN_AIRPORT_ID": 12478, "DEST_AIRPORT_ID": 12892,
}
NEXT_DAY = {**FLIGHT, "FL_DATE": "2025-05-16"}
CLASSIFY = {"request_id": "r1", "mode": "live", "instances": [FLIGHT, FLIGHT]}
LABELS = {
    "request_id": "r1", "mode": "live", "labels": ["on_time", "severe_delay"],
    "outcomes": [{"ARR_DELAY": -11.0}, {"ARR_DELAY": 88.0}],
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "DATA_DIR", str(tmp_path))
    with TestClient(app) as c:
        state["history"].wait_loaded()   # o carregamento inicial corre numa thread
        yield c


def with_history(client):
    client.post("/classify", json=CLASSIFY)
    client.post("/labels", json=LABELS)


def request_df(*flights):
    return pd.DataFrame(list(flights))


def test_labels_enter_the_cache(client):
    with_history(client)
    cache = state["history"]
    assert len(cache._rows) == 2
    assert cache.covers("live", "2025-05-09")


def test_cache_gives_the_same_features_as_reading_the_database(client):
    with_history(client)
    cache = state["history"]
    queries = history_queries(request_df(NEXT_DAY, FLIGHT))
    start = cache._ready[0]
    expected = compute_history(queries, storage.load_history("live", start))
    got = cache.features(queries)
    assert got.notna().to_numpy().any()          # o teste só vale se houver valores
    pd.testing.assert_frame_equal(got, expected)


def test_classify_does_not_read_the_database_when_the_cache_covers(client, monkeypatch):
    with_history(client)

    def no_history(*args, **kwargs):
        raise AssertionError("com a cache, o /classify não devia ler a BD")
    monkeypatch.setattr(app_module, "load_history", no_history)
    r = client.post("/classify", json={"request_id": "r2", "mode": "live", "instances": [NEXT_DAY]})
    assert r.status_code == 200


def test_older_request_reads_the_database(client, monkeypatch):
    with_history(client)
    calls = []
    monkeypatch.setattr(app_module, "load_history", lambda *a: calls.append(a) or storage.load_history(*a))
    old = {**FLIGHT, "FL_DATE": "2025-04-01"}       # antes da janela da cache
    assert client.post("/classify", json={"request_id": "r3", "mode": "live", "instances": [old]}).status_code == 200
    assert len(calls) == 1


def test_repeated_labels_do_not_duplicate_flights(client):
    with_history(client)
    client.post("/labels", json=LABELS)
    assert len(state["history"]._rows) == 2


def test_sandbox_labels_do_not_enter_the_cache(client):
    client.post("/classify", json={**CLASSIFY, "mode": "sandbox"})
    client.post("/labels", json={**LABELS, "mode": "sandbox"})
    assert state["history"]._rows.empty


def test_flights_out_of_the_window_leave_the_cache(client):
    with_history(client)
    later = {**FLIGHT, "FL_DATE": "2025-05-30"}
    client.post("/classify", json={"request_id": "r4", "mode": "live", "instances": [later]})
    client.post("/labels", json={"request_id": "r4", "mode": "live", "labels": ["on_time"],
                                 "outcomes": [{"ARR_DELAY": 0.0}]})
    cache = state["history"]
    assert cache._ready[0] == "2025-05-23"           # 7 dias antes do voo mais recente
    assert cache._rows["request_id"].tolist() == ["r4"]


def test_cache_is_loaded_at_startup(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "DATA_DIR", str(tmp_path))
    with TestClient(app) as c:
        with_history(c)
    with TestClient(app):                             # novo arranque: lê a BD para memória
        state["history"].wait_loaded()
        assert len(state["history"]._rows) == 2


def test_before_loading_the_cache_does_not_cover(monkeypatch, tmp_path):
    # enquanto o carregamento inicial não acaba, o /classify lê a BD como antes
    monkeypatch.setattr(storage, "DATA_DIR", str(tmp_path))
    cache = history_cache.HistoryCache("live", 7)
    assert not cache.covers("live", "2025-05-09")
    cache.start_loading()
    cache.wait_loaded()
    assert cache.covers("live", "2025-05-09")


def test_database_error_turns_the_cache_off_and_classify_still_answers(client, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("disco cheio")
    monkeypatch.setattr(history_cache, "load_history", broken)
    with_history(client)                              # o add() falha
    assert not state["history"].covers("live", "2025-05-09")
    r = client.post("/classify", json={"request_id": "r2", "mode": "live", "instances": [NEXT_DAY]})
    assert r.status_code == 200

    # a BD volta: o /labels seguinte carrega tudo outra vez
    monkeypatch.setattr(history_cache, "load_history", storage.load_history)
    client.post("/labels", json=LABELS)
    assert state["history"].covers("live", "2025-05-09")
    assert len(state["history"]._rows) == 2
