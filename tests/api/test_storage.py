"""Gravação de previsões e labels no volume (pasta temporária nos testes)."""

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from flight_delay.serving import storage
from flight_delay.serving.app import app, state

FLIGHT = {
    "FL_DATE": "2025-05-15", "OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK", "DEST": "LAX",
    "CRS_DEP_TIME": 830, "CRS_ARR_TIME": 1145, "CRS_ELAPSED_TIME": 375, "DISTANCE": 2475,
}
CLASSIFY = {"request_id": "r1", "mode": "live", "instances": [FLIGHT, FLIGHT]}
LABELS = {
    "request_id": "r1", "mode": "live", "labels": ["on_time", "severe_delay"],
    "outcomes": [{"ARR_DELAY": -11.0, "DEP_TIME": 851}, {"ARR_DELAY": 88.0, "EXTRA": "x"}],
}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(storage, "DATA_DIR", str(tmp_path))
    with TestClient(app) as c:
        # o histórico em memória carrega numa thread: esperar, para nenhum teste
        # mexer no ficheiro da BD com ela ainda aberta
        state["history"].wait_loaded()
        yield c


def query(tmp_path, sql):
    db = sqlite3.connect(tmp_path / "monitoring.db")
    rows = db.execute(sql).fetchall()
    db.close()
    return rows


def labels_with(*outcomes):
    return {"request_id": "r1", "mode": "live", "labels": ["on_time"] * len(outcomes),
            "outcomes": list(outcomes)}


def test_predictions_and_labels_can_be_joined(client, tmp_path):
    assert client.post("/classify", json=CLASSIFY).status_code == 200
    assert client.post("/labels", json=LABELS).status_code == 200
    rows = query(tmp_path, """
        SELECT position, f.op_unique_carrier, p.prediction, l.label, o.arr_delay
        FROM predictions p
        JOIN flights f USING (request_id, position)
        JOIN labels l USING (request_id, position)
        JOIN outcomes o USING (request_id, position)
        ORDER BY position""")
    assert rows == [(0, "AA", "on_time", "on_time", -11.0), (1, "AA", "on_time", "severe_delay", 88.0)]


def test_new_rows_leave_old_json_columns_null(client, tmp_path):
    client.post("/classify", json=CLASSIFY)
    client.post("/labels", json=LABELS)
    assert query(tmp_path, "SELECT COUNT(*) FROM predictions WHERE flight IS NOT NULL") == [(0,)]
    assert query(tmp_path, "SELECT COUNT(*) FROM labels WHERE outcome IS NOT NULL") == [(0,)]


def test_outcomes_keep_unknown_fields_in_raw(client, tmp_path):
    client.post("/labels", json=LABELS)
    rows = query(tmp_path, "SELECT position, dep_time, carrier_delay, raw FROM outcomes ORDER BY position")
    assert rows[0][:3] == (0, 851, None)                      # campo que não veio -> NULL
    assert json.loads(rows[1][3]) == LABELS["outcomes"][1]    # EXTRA só existe no raw


def test_repeated_request_is_not_duplicated(client, tmp_path):
    client.post("/classify", json=CLASSIFY)
    client.post("/classify", json=CLASSIFY)
    assert query(tmp_path, "SELECT COUNT(*) FROM predictions") == [(2,)]
    assert query(tmp_path, "SELECT COUNT(*) FROM flights") == [(2,)]


def test_request_without_id_is_not_saved(client, tmp_path):
    # é o caso do smoke test do CI e do deploy
    assert client.post("/classify", json={"instances": [FLIGHT]}).status_code == 200
    # a BD já existe (criada no arranque), mas fica vazia
    assert query(tmp_path, "SELECT COUNT(*) FROM predictions") == [(0,)]
    assert query(tmp_path, "SELECT COUNT(*) FROM flights") == [(0,)]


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


# --- histórico (load_history) ---

def test_history_joins_flight_and_result(client):
    client.post("/classify", json=CLASSIFY)
    client.post("/labels", json=LABELS)
    hist = storage.load_history("live", "2025-05-01")
    assert list(hist.columns) == storage.HISTORY_COLUMNS
    assert hist[["origin", "op_unique_carrier", "arr_delay", "target"]].values.tolist() == [
        ["JFK", "AA", -11.0, 0], ["JFK", "AA", 88.0, 2]]


def test_history_skips_flights_like_the_training_cleaning(client):
    client.post("/classify", json=CLASSIFY)
    # sem ARR_DELAY e chegada antes da partida (-400 + 375 < 0)
    client.post("/labels", json=labels_with({"ARR_DELAY": None}, {"ARR_DELAY": -400.0}))
    assert storage.load_history("live", "2025-05-01").empty
    # cancelado ou desviado
    client.post("/labels", json=labels_with({"ARR_DELAY": 5.0, "CANCELLED": 1.0},
                                             {"ARR_DELAY": 5.0, "DIVERTED": 1.0}))
    assert storage.load_history("live", "2025-05-01").empty


def test_history_needs_flight_and_result(client):
    client.post("/labels", json=LABELS)        # resultado sem voo guardado
    assert storage.load_history("live", "2025-05-01").empty
    client.post("/classify", json={**CLASSIFY, "request_id": "r2"})   # voo sem resultado
    assert storage.load_history("live", "2025-05-01").empty


def test_load_history_filters_mode_and_date(client):
    client.post("/classify", json=CLASSIFY)
    client.post("/labels", json=LABELS)
    assert len(storage.load_history("live", "2025-05-01")) == 2
    assert len(storage.load_history("live", "2025-05-16")) == 0   # voos mais antigos
    assert len(storage.load_history("sandbox", "2025-05-01")) == 0
    assert len(storage.load_history(None, "2025-05-01")) == 0      # pedido sem mode


def test_load_history_before_any_write(client, tmp_path):
    # as tabelas ainda não existem: são criadas na leitura em vez de dar erro
    assert storage.load_history("live", "2025-05-01").empty
    assert query(tmp_path, "SELECT COUNT(*) FROM flights") == [(0,)]


# --- BD criada por uma versão antiga (só predictions e labels, com JSON) ---

def old_database(tmp_path):
    db = sqlite3.connect(tmp_path / "monitoring.db")
    db.executescript("""
        CREATE TABLE predictions (request_id TEXT, position INTEGER, mode TEXT, received_at TEXT,
            model_uri TEXT, flight TEXT, prediction TEXT, PRIMARY KEY (request_id, position));
        CREATE TABLE labels (request_id TEXT, position INTEGER, mode TEXT, received_at TEXT,
            label TEXT, outcome TEXT, PRIMARY KEY (request_id, position));""")
    db.execute("INSERT INTO predictions VALUES ('antigo', 0, 'live', 't', 'm', ?, 'on_time')",
               (json.dumps(FLIGHT),))
    db.execute("INSERT INTO labels VALUES ('antigo', 0, 'live', 't', 'moderate_delay', ?)",
               (json.dumps({"ARR_DELAY": 30.0, "WEATHER_DELAY": 10.0}),))
    db.commit()
    db.close()


def start_api(monkeypatch, tmp_path):
    # Arranca a API só depois de a BD antiga existir (a fixture client arranca-a logo,
    # e a migração corre no arranque).
    monkeypatch.setattr(storage, "DATA_DIR", str(tmp_path))
    return TestClient(app)


def test_old_json_rows_are_copied_at_startup(monkeypatch, tmp_path):
    old_database(tmp_path)
    with start_api(monkeypatch, tmp_path) as client:
        # migrado no arranque, antes de qualquer pedido
        assert query(tmp_path, "SELECT COUNT(*) FROM flights WHERE request_id = 'antigo'") == [(1,)]
        client.post("/classify", json=CLASSIFY)
    # dados antigos copiados para as tabelas novas...
    assert query(tmp_path, "SELECT origin, crs_dep_time FROM flights WHERE request_id = 'antigo'") == [("JFK", 830)]
    assert query(tmp_path, "SELECT arr_delay, weather_delay FROM outcomes WHERE request_id = 'antigo'") == [(30.0, 10.0)]
    # ...e mantidos no JSON original
    assert query(tmp_path, "SELECT COUNT(*) FROM predictions WHERE flight IS NOT NULL") == [(1,)]
    assert query(tmp_path, "SELECT COUNT(*) FROM predictions") == [(3,)]
    # e entram no histórico como os novos
    assert storage.load_history("live", "2025-05-01")["request_id"].tolist() == ["antigo"]


def test_migration_runs_only_once(monkeypatch, tmp_path):
    old_database(tmp_path)
    with start_api(monkeypatch, tmp_path):
        pass
    assert query(tmp_path, "PRAGMA user_version") == [(storage.SCHEMA_VERSION,)]
    with start_api(monkeypatch, tmp_path):  # segundo arranque: não volta a copiar
        pass
    assert query(tmp_path, "SELECT COUNT(*) FROM flights WHERE request_id = 'antigo'") == [(1,)]


def test_requests_do_not_migrate(client, tmp_path):
    # BD antiga a aparecer com a API já a correr: os pedidos não migram (só o arranque),
    # para nunca atrasarem uma resposta.
    (tmp_path / "monitoring.db").unlink()
    old_database(tmp_path)
    client.post("/classify", json=CLASSIFY)
    assert query(tmp_path, "SELECT COUNT(*) FROM flights WHERE request_id = 'antigo'") == [(0,)]
