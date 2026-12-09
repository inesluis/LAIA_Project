"""Features de histórico partilhadas (flight_delay/features/history.py)."""

import numpy as np
import pandas as pd
import pytest

# O airportsdata (fusos dos aeroportos) só está no requirements do treino, não no da API
# que o CI instala: sem ele estes testes são ignorados em vez de falharem.
pytest.importorskip("airportsdata")

import flight_delay.training.preprocessing.preprocessing_v7 as p7  # noqa: E402
from flight_delay.features.history import (  # noqa: E402
    HISTORY_FEATURES,
    compute_history,
    history_features,
    history_queries,
)

AIRPORTS = {"ATL": (10397, 13), "JFK": (12478, 36), "LAX": (12892, 6), "ORD": (13930, 17), "DFW": (11298, 48)}


def raw_flights(n=3000, seed=0):
    """Voos sintéticos com as colunas do dataset BTS do treino."""
    rng = np.random.default_rng(seed)
    codes = list(AIRPORTS)
    orig = rng.choice(codes, n)
    dest = np.array([rng.choice([c for c in codes if c != o]) for o in orig])
    dates = pd.Timestamp("2023-03-01") + pd.to_timedelta(rng.integers(0, 15, n), unit="D")
    dep = rng.integers(5, 23, n) * 100 + rng.choice([0, 15, 30, 45], n)   # horas repetidas -> empates
    elapsed = rng.integers(60, 360, n)
    return pd.DataFrame({
        "Year": dates.year, "Quarter": dates.quarter, "Month": dates.month, "DayofMonth": dates.day,
        "DayOfWeek": dates.dayofweek + 1, "FlightDate": dates.strftime("%Y-%m-%d"),
        "Reporting_Airline": rng.choice(["AA", "DL", "UA", "WN"], n),
        "OriginAirportID": [AIRPORTS[o][0] for o in orig], "OriginCityMarketID": 1,
        "OriginStateFips": [AIRPORTS[o][1] for o in orig], "Origin": orig,
        "DestAirportID": [AIRPORTS[d][0] for d in dest], "DestCityMarketID": 2,
        "DestStateFips": [AIRPORTS[d][1] for d in dest], "Dest": dest,
        "CRSDepTime": dep, "CRSArrTime": 1200, "CRSElapsedTime": elapsed.astype(float),
        "Distance": (elapsed * 7.5).astype(float), "DistanceGroup": elapsed // 60,
        "Cancelled": 0.0, "Diverted": 0.0,
        "ArrDelay": np.round(rng.exponential(25, n) - 15),
    })


@pytest.fixture(scope="module")
def training_df():
    """Dataset como o add_history_features o recebe no treino (v7)."""
    df = p7.upper_columns_names(p7.add_target(raw_flights()))
    df = p7.type_transformation(p7.clean_flight_data(df))
    return p7._sort_chronologically(df)


def assert_same(got, expected):
    assert list(got.columns) == list(expected.columns)
    np.testing.assert_allclose(got.to_numpy(dtype="float64"), expected.to_numpy(dtype="float64"),
                               rtol=1e-6, equal_nan=True)


def test_same_feature_names_as_training():
    assert HISTORY_FEATURES == p7.HISTORY_FEATURES


def test_same_values_as_training(training_df):
    # no treino o mesmo dataset é consultas e histórico
    expected = p7.add_history_features(training_df)[HISTORY_FEATURES]
    got = history_features(training_df, training_df)
    assert got.notna().to_numpy().mean() > 0.5        # o teste só vale se houver valores
    assert_same(got, expected)


def test_serving_path_gives_training_values(training_df):
    # serving: voos do último dia como pedido (baralhados, índice próprio) e todos os voos
    # com resultado como histórico, no formato do storage.load_history
    expected = p7.add_history_features(training_df)[HISTORY_FEATURES]
    last_day = training_df["FLIGHTDATE"] == training_df["FLIGHTDATE"].max()
    req = training_df[last_day].sample(frac=1, random_state=1)
    request = pd.DataFrame({
        "FL_DATE": pd.to_datetime(req["FLIGHTDATE"]).dt.date, "ORIGIN": req["ORIGIN"].astype(str),
        "ORIGIN_AIRPORT_ID": req["ORIGINAIRPORTID"].astype(int), "DEST_AIRPORT_ID": req["DESTAIRPORTID"].astype(int),
        "OP_UNIQUE_CARRIER": req["REPORTING_AIRLINE"].astype(str), "CRS_DEP_TIME": req["CRSDEPTIME"],
    }).set_axis(req.index + 10_000)   # índice diferente do treino: o resultado tem de o seguir
    landed = pd.DataFrame({
        "fl_date": training_df["FLIGHTDATE"], "origin": training_df["ORIGIN"].astype(str),
        "origin_airport_id": training_df["ORIGINAIRPORTID"].astype(int),
        "dest_airport_id": training_df["DESTAIRPORTID"].astype(int),
        "op_unique_carrier": training_df["REPORTING_AIRLINE"].astype(str),
        "crs_dep_time": training_df["CRSDEPTIME"], "crs_elapsed_time": training_df["CRSELAPSEDTIME"],
        "arr_delay": training_df["ARRDELAY"], "target": training_df["TARGET"],
    })
    got = compute_history(history_queries(request), landed)
    assert list(got.index) == list(request.index)      # mesma ordem e índice do pedido
    assert_same(got.set_axis(req.index), expected.loc[req.index])


def one_landed_flight():
    # ATL (UTC-5 em janeiro): parte 08:00 locais, voo de 60 min, 30 min de atraso
    # -> aterra às 09:30 locais (14:30 UTC)
    return pd.DataFrame({
        "fl_date": ["2025-01-15"], "origin": ["ATL"], "origin_airport_id": [10397],
        "dest_airport_id": [12478], "op_unique_carrier": ["DL"], "crs_dep_time": [800],
        "crs_elapsed_time": [60.0], "arr_delay": [30.0], "target": [1],
    })


def request(**overrides):
    flight = {"FL_DATE": "2025-01-15", "ORIGIN": "ATL", "ORIGIN_AIRPORT_ID": 10397,
              "DEST_AIRPORT_ID": 12478, "OP_UNIQUE_CARRIER": "DL", "CRS_DEP_TIME": 931}
    return pd.DataFrame([{**flight, **overrides}])


def test_only_flights_landed_before_departure_count():
    hist = one_landed_flight()
    before = compute_history(history_queries(request(CRS_DEP_TIME=929)), hist)
    after = compute_history(history_queries(request(CRS_DEP_TIME=931)), hist)
    assert np.isnan(before.loc[0, "ORIG_MEANDELAY_LAST5"])
    assert after.loc[0, "ORIG_MEANDELAY_LAST5"] == 30.0
    assert after.loc[0, "ROUTE_SEVERE_LAST5"] == 0.0
    assert after.loc[0, "ORIG_PCT_DELAYED_TODAY"] == 100.0
    assert np.isnan(after.loc[0, "ORIG_PCT_DELAYED_YESTERDAY"])
    # no dia seguinte, o voo conta para o "ontem"
    next_day = compute_history(history_queries(request(FL_DATE="2025-01-16")), hist)
    assert next_day.loc[0, "ORIG_PCT_DELAYED_YESTERDAY"] == 100.0


def test_missing_values_give_nan_without_dropping_flights():
    hist = one_landed_flight()
    req = pd.concat([request(ORIGIN_AIRPORT_ID=None), request(ORIGIN="XXX"),
                     request(OP_UNIQUE_CARRIER=None), request(CRS_DEP_TIME=None)], ignore_index=True)
    got = compute_history(history_queries(req), hist)
    assert len(got) == 4
    assert np.isnan(got.loc[0, "ORIG_MEANDELAY_LAST5"])        # sem aeroporto
    assert got.loc[0, "AIRLINE_MEANDELAY_LAST5"] == 30.0        # a companhia continua a contar
    assert got.loc[1].isna().all()                              # fuso desconhecido: sem partida em UTC
    assert np.isnan(got.loc[2, "AIRLINE_MEANDELAY_LAST5"])      # sem companhia
    assert got.loc[3].isna().all()                              # sem hora de partida


@pytest.mark.parametrize("landed", [None, one_landed_flight().iloc[0:0]])
def test_no_history_gives_all_nan(landed):
    got = compute_history(history_queries(request()), landed)
    assert list(got.columns) == HISTORY_FEATURES
    assert got.isna().all().all()
