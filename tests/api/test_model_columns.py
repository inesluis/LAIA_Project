"""O modelo recebe as colunas da sua assinatura (v1, v6, v7)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from mlflow.types import ColSpec, Schema

# Sem o airportsdata (usado pelo features/history.py) estes testes são ignorados.
pytest.importorskip("airportsdata")

from flight_delay.features.history import HISTORY_FEATURES  # noqa: E402
from flight_delay.serving import app  # noqa: E402

LEADERBOARD_FLIGHT = {
    "FL_DATE": "2024-01-08", "YEAR": 2024, "QUARTER": 1, "MONTH": 1,
    "DAY_OF_MONTH": 8, "DAY_OF_WEEK": 1, "OP_UNIQUE_CARRIER": "9E",
    "ORIGIN_AIRPORT_ID": 12953, "ORIGIN_CITY_MARKET_ID": 31703, "ORIGIN": "LGA",
    "ORIGIN_STATE_FIPS": 36, "DEST_AIRPORT_ID": 13871, "DEST_CITY_MARKET_ID": 33316,
    "DEST": "OMA", "DEST_STATE_FIPS": 31, "CRS_DEP_TIME": 856, "CRS_ARR_TIME": 1135,
    "CRS_ELAPSED_TIME": 219.0, "DISTANCE": 1148.0, "DISTANCE_GROUP": 5,
}

# Assinaturas como as do MLflow (tiradas do prepare_data de cada versão)
V1 = [
    ("YEAR", "integer"), ("QUARTER", "integer"), ("MONTH", "integer"), ("DAYOFMONTH", "integer"),
    ("DAYOFWEEK", "integer"), ("REPORTING_AIRLINE", "string"), ("ORIGINAIRPORTID", "long"),
    ("ORIGINCITYMARKETID", "long"), ("ORIGINSTATEFIPS", "long"), ("DESTAIRPORTID", "long"),
    ("DESTCITYMARKETID", "long"), ("DESTSTATEFIPS", "long"), ("CRSELAPSEDTIME", "long"),
    ("DISTANCE", "long"), ("DISTANCEGROUP", "integer"), ("MILESPERMINUTE", "double"),
    ("CRSARRHOUR", "long"), ("CRSDEPHOUR", "long"), ("CRSARRMINUTE", "long"), ("CRSDEPMINUTE", "long"),
]
CYCLIC = [("MONTH_SIN", "float"), ("MONTH_COS", "float"), ("DAYOFWEEK_SIN", "float"),
          ("DAYOFWEEK_COS", "float"), ("CRSDEPTIME_SIN", "double"), ("CRSDEPTIME_COS", "double")]
V7 = V1 + [("ORIGIN", "string")] + [(h, "float") for h in HISTORY_FEATURES] + CYCLIC
INTERACTIONS = ["ROUTE", "AIRLINE_ORIG", "AIRLINE_DEST", "AIRLINE_DEPHOUR",
                "ORIG_MONTH", "ORIG_DEPHOUR", "DEST_ARRHOUR"]
V6 = V7 + [(name, "long") for name in INTERACTIONS]


def schema(columns):
    return Schema([ColSpec(dtype, name) for name, dtype in columns])


class SpyModel:
    # guarda o que a API lhe entrega
    def predict(self, df):
        self.df = df
        return [0] * len(df)


@pytest.fixture
def client():
    with TestClient(app.app) as c:
        yield c


def classify(client, columns, flights):
    spy = SpyModel()
    app.state["model"] = spy
    app.state["schema"] = schema(columns) if columns is not None else None
    r = client.post("/classify", json={"request_id": "r1", "mode": "live", "instances": flights})
    return r, spy


def test_v1_gets_its_columns_without_reading_history(client, monkeypatch):
    def no_history(*args, **kwargs):
        raise AssertionError("a v1 não tem histórico: a BD não devia ser lida")
    monkeypatch.setattr(app, "load_history", no_history)
    r, spy = classify(client, V1, [LEADERBOARD_FLIGHT])
    assert r.status_code == 200
    assert list(spy.df.columns) == [name for name, _ in V1]
    row = spy.df.iloc[0]
    assert (row["CRSDEPHOUR"], row["CRSDEPMINUTE"], row["CRSARRHOUR"]) == (8, 56, 11)
    assert row["MILESPERMINUTE"] == pytest.approx(1148 / 219)
    assert spy.df["YEAR"].dtype == "int32" and spy.df["DISTANCE"].dtype == "int64"


def test_v7_gets_history_and_cyclic(client):
    r, spy = classify(client, V7, [LEADERBOARD_FLIGHT, LEADERBOARD_FLIGHT])
    assert r.status_code == 200
    assert list(spy.df.columns) == [name for name, _ in V7]
    assert len(spy.df.columns) == 60
    assert spy.df[HISTORY_FEATURES].isna().all().all()     # BD vazia: histórico em falta
    assert spy.df["MONTH_SIN"].iloc[0] == pytest.approx(0.0, abs=1e-6)   # janeiro
    assert spy.df["ORIGIN"].iloc[0] == "LGA"


def test_sandbox_does_not_read_history(client, monkeypatch):
    def no_history(*args, **kwargs):
        raise AssertionError("a sandbox não calcula histórico: a BD não devia ser lida")
    monkeypatch.setattr(app, "load_history", no_history)
    errors = app.metrics.STORAGE_ERRORS._value.get()
    app.state["model"], app.state["schema"] = SpyModel(), schema(V7)
    r = client.post("/classify", json={"mode": "sandbox", "instances": [LEADERBOARD_FLIGHT]})
    assert r.status_code == 200
    assert app.state["model"].df[HISTORY_FEATURES].isna().all().all()
    # um erro na leitura seria apanhado pela API: confirma que nem sequer houve tentativa
    assert app.metrics.STORAGE_ERRORS._value.get() == errors


def test_live_without_history_does_not_read_db(client, monkeypatch):
    def no_history(*args, **kwargs):
        raise AssertionError("USE_HISTORY=False: a BD não devia ser lida")
    monkeypatch.setattr(app, "load_history", no_history)
    monkeypatch.setattr(app, "USE_HISTORY", False)
    errors = app.metrics.STORAGE_ERRORS._value.get()
    app.state["model"], app.state["schema"] = SpyModel(), schema(V7)
    r = client.post("/classify", json={"mode": "live", "instances": [LEADERBOARD_FLIGHT]})
    assert r.status_code == 200
    assert app.state["model"].df[HISTORY_FEATURES].isna().all().all()
    assert app.metrics.STORAGE_ERRORS._value.get() == errors


def test_live_with_history_reads_db(client, monkeypatch):
    calls = []
    def fake_load(mode, since):
        calls.append(mode)
        return None
    monkeypatch.setattr(app, "load_history", fake_load)
    monkeypatch.setattr(app, "USE_HISTORY", True)
    app.state["model"], app.state["schema"] = SpyModel(), schema(V7)
    r = client.post("/classify", json={"mode": "live", "instances": [LEADERBOARD_FLIGHT]})
    assert r.status_code == 200
    assert calls == ["live"]


def test_v6_gets_interactions(client):
    r, spy = classify(client, V6, [LEADERBOARD_FLIGHT])
    assert r.status_code == 200
    row = spy.df.iloc[0]
    airline = int.from_bytes(b"9E", "big")
    assert row["ROUTE"] == 12953 * 100_000 + 13871
    assert row["AIRLINE_ORIG"] == airline * 100_000 + 12953
    assert row["AIRLINE_DEPHOUR"] == airline * 100_000 + 8
    assert row["DEST_ARRHOUR"] == 13871 * 100_000 + 11


def test_missing_values_keep_valid_types(client):
    flight = {**LEADERBOARD_FLIGHT, "OP_UNIQUE_CARRIER": None, "CRS_ELAPSED_TIME": 0}
    r, spy = classify(client, V6, [LEADERBOARD_FLIGHT, flight])
    assert r.status_code == 200
    assert len(spy.df) == 2
    assert spy.df["AIRLINE_ORIG"].iloc[1] == 0                # inteiro em falta -> 0 (shortcut)
    assert np.isnan(spy.df["MILESPERMINUTE"].iloc[1])          # double aceita NaN


def test_unknown_column_gives_500_without_leaking(client):
    r, _ = classify(client, V1 + [("COLUNA_INVENTADA", "long")], [LEADERBOARD_FLIGHT])
    assert r.status_code == 500
    assert "COLUNA_INVENTADA" not in r.text


def test_dummy_model_without_signature_still_works(client):
    r, spy = classify(client, None, [LEADERBOARD_FLIGHT])
    assert r.status_code == 200
    assert set(HISTORY_FEATURES) <= set(spy.df.columns)
