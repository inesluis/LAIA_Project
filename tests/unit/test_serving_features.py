"""Features por linha da serving (serving/features_alterado.py) = as do treino de cada versão.

Os mesmos voos passam pelo prepare_data de cada versão (v1-v7) e pelo build_features da
serving. Todas as colunas por linha que o modelo dessa versão recebe têm de existir na
serving com os mesmos valores. O histórico tem o seu próprio teste (test_history.py).
"""

import importlib

import numpy as np
import pandas as pd
import pytest

from flight_delay.serving.features_alterado import build_features

VERSIONS = [f"v{i}" for i in range(1, 8)]
AIRPORTS = {"ATL": (10397, 13), "JFK": (12478, 36), "LAX": (12892, 6), "ORD": (13930, 17)}


def raw_flights(n=400, seed=0):
    """Voos sintéticos válidos (nenhum é removido pelo clean_flight_data), em formato BTS."""
    rng = np.random.default_rng(seed)
    codes = list(AIRPORTS)
    orig = rng.choice(codes, n)
    dest = np.array([rng.choice([c for c in codes if c != o]) for o in orig])
    dates = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    elapsed = rng.integers(45, 400, n)
    return pd.DataFrame({
        "RowId": np.arange(n),     # para alinhar os voos depois de o treino os reordenar
        "Year": dates.year, "Quarter": dates.quarter, "Month": dates.month, "DayofMonth": dates.day,
        "DayOfWeek": dates.dayofweek + 1,
        "Reporting_Airline": rng.choice(["AA", "DL", "UA", "WN", "9E"], n),
        "OriginAirportID": [AIRPORTS[o][0] for o in orig], "OriginCityMarketID": 31703,
        "Origin": orig, "OriginStateFips": [AIRPORTS[o][1] for o in orig],
        "DestAirportID": [AIRPORTS[d][0] for d in dest], "DestCityMarketID": 33316,
        "DestStateFips": [AIRPORTS[d][1] for d in dest],
        "CRSDepTime": rng.integers(0, 24, n) * 100 + rng.integers(0, 60, n),
        "CRSArrTime": rng.integers(0, 24, n) * 100 + rng.integers(0, 60, n),
        "ArrDelay": np.round(rng.exponential(25, n) - 15),
        "Cancelled": 0.0, "Diverted": 0.0,
        "CRSElapsedTime": elapsed.astype(float), "Distance": (elapsed * 7.3).round(),
        "DistanceGroup": elapsed // 60 + 1,
    })


def request_from(raw):
    """Os mesmos voos como chegam ao /classify (nomes do BTS atual)."""
    return pd.DataFrame({
        "FL_DATE": pd.to_datetime(dict(year=raw["Year"], month=raw["Month"], day=raw["DayofMonth"])).dt.date,
        "YEAR": raw["Year"], "QUARTER": raw["Quarter"], "MONTH": raw["Month"],
        "DAY_OF_MONTH": raw["DayofMonth"], "DAY_OF_WEEK": raw["DayOfWeek"],
        "OP_UNIQUE_CARRIER": raw["Reporting_Airline"], "ORIGIN": raw["Origin"],
        "ORIGIN_AIRPORT_ID": raw["OriginAirportID"], "ORIGIN_CITY_MARKET_ID": raw["OriginCityMarketID"],
        "ORIGIN_STATE_FIPS": raw["OriginStateFips"], "DEST_AIRPORT_ID": raw["DestAirportID"],
        "DEST_CITY_MARKET_ID": raw["DestCityMarketID"], "DEST_STATE_FIPS": raw["DestStateFips"],
        "CRS_DEP_TIME": raw["CRSDepTime"], "CRS_ARR_TIME": raw["CRSArrTime"],
        "CRS_ELAPSED_TIME": raw["CRSElapsedTime"], "DISTANCE": raw["Distance"],
        "DISTANCE_GROUP": raw["DistanceGroup"],
    })


def load_version(version):
    if version != "v1":
        # v2-v7 calculam o histórico, que precisa do airportsdata (não está no requirements
        # da API que o CI instala): sem ele estas versões são ignoradas em vez de falharem.
        pytest.importorskip("airportsdata")
    return importlib.import_module(f"flight_delay.training.preprocessing.preprocessing_{version}")


@pytest.mark.parametrize("version", VERSIONS)
def test_row_features_match_training(version):
    pp = load_version(version)
    raw = raw_flights()
    training = pp.prepare_data(raw.copy(), treino=True).set_index("ROWID").sort_index()
    serving = build_features(request_from(raw))

    history = set(getattr(pp, "HISTORY_FEATURES", []))
    columns = [c for c in training.columns if c not in history and c != "TARGET"]
    assert len(training) == len(serving)                # nenhum voo removido no treino
    assert not set(columns) - set(serving.columns)      # a serving tem todas as colunas
    for col in columns:
        expected, got = training[col], serving[col]
        if col in ("REPORTING_AIRLINE", "ORIGIN"):
            assert expected.astype(str).tolist() == got.astype(str).tolist(), col
        elif pd.api.types.is_float_dtype(expected):
            # MILESPERMINUTE e cíclicas: só arredondamentos de float32/float64
            np.testing.assert_allclose(got.to_numpy(dtype="float64"), expected.to_numpy(dtype="float64"),
                                       rtol=1e-6, err_msg=col)
        else:
            # inteiros (IDs, horas, chaves das interações ~1e9): iguais, sem tolerância
            np.testing.assert_array_equal(got.to_numpy(dtype="float64"), expected.to_numpy(dtype="float64"),
                                          err_msg=col)


def test_missing_values_keep_every_flight():
    raw = raw_flights(n=3)
    req = request_from(raw).astype(object)
    req.loc[1, :] = None                                 # voo com todos os campos vazios
    req.loc[2, "CRS_ELAPSED_TIME"] = 0
    got = build_features(req)
    assert len(got) == 3 and list(got.index) == [0, 1, 2]
    assert got.loc[1, "REPORTING_AIRLINE"] == "UNKNOWN"
    assert np.isnan(got.loc[1, "AIRLINE_ORIG"])         # sem companhia: interação em falta
    assert np.isnan(got.loc[2, "MILESPERMINUTE"])       # tempo de voo inválido: sem divisão por zero
    assert got.loc[0].drop("ORIGIN").notna().all()
