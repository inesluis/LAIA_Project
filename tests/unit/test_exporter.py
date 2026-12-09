import json
import sqlite3
from datetime import datetime, timezone

import pytest
from prometheus_client import REGISTRY

from flight_delay.monitoring.exporter import refresh
from flight_delay.serving.storage import TABLES


def utc(*args):
    return datetime(*args, tzinfo=timezone.utc)


def add(con, n, when, carrier="AA", distance=500.0, label="on_time", pred="on_time", tag=""):
    flight = json.dumps({"OP_UNIQUE_CARRIER": carrier, "ORIGIN": "JFK", "DISTANCE": distance})
    for i in range(n):
        rid = f"{tag}{when.isoformat()}-{carrier}-{i}"
        con.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?,?)",
                    (rid, 0, "live", when.isoformat(), "m", flight, pred))
        con.execute("INSERT INTO labels VALUES (?,?,?,?,?,?)", (rid, 0, "live", when.isoformat(), label, "{}"))


@pytest.fixture
def path(tmp_path):
    return tmp_path / "monitoring.db"


@pytest.fixture
def con(path):
    db = sqlite3.connect(path)
    db.executescript(TABLES)
    yield db
    db.close()


def value(name, **labels):
    return REGISTRY.get_sample_value(name, labels)


def test_f1_do_dia_completo_global_e_por_companhia(con, path):
    add(con, 20, utc(2026, 12, 1, 10), label="on_time")
    add(con, 20, utc(2026, 12, 1, 11), label="moderate_delay")  # modelo diz sempre on_time
    add(con, 5, utc(2026, 12, 1, 12), carrier="ZZ")  # poucos voos: ignorado
    con.commit()
    refresh(path, now=utc(2026, 12, 3, 0))  # 1/12 acabou há 24 h, já passou a espera de 12 h
    assert value("flights_macro_f1", scope="global", group="all") == pytest.approx(
        (2 * 25 / (25 + 45) + 0 + 0) / 3)  # on_time: 25 certos (20 AA + 5 ZZ), 25 reais, 45 previstos
    assert value("flights_macro_f1", scope="carrier", group="AA") == pytest.approx(2 * 20 / 60 / 3)
    assert value("flights_macro_f1", scope="carrier", group="ZZ") is None
    assert value("flights_precision", classe="on_time") == pytest.approx(25 / 45)
    assert value("flights_recall", classe="on_time") == 1.0
    assert value("flights_recall", classe="moderate_delay") == 0.0  # nenhum atraso moderado apanhado
    assert value("flights_precision", classe="moderate_delay") is None  # nunca previu essa classe
    assert value("flights_macro_f1_flights", scope="global", group="all") == 45
    # sempre on_time: 25 dos 45 voos são on_time; o dia aparece também na evolução diária
    share = 25 / 45
    assert value("flights_macro_f1_baseline", scope="global") == pytest.approx(2 * share / (1 + share) / 3)
    assert value("flights_macro_f1_daily", day="2026-12-01") == value("flights_macro_f1", scope="global", group="all")
    assert value("flights_quality_window_start_seconds") == utc(2026, 12, 1).timestamp()
    assert value("flights_exporter_last_success_seconds") == utc(2026, 12, 3, 0).timestamp()


def test_dia_ainda_incompleto_nao_e_avaliado(con, path):
    add(con, 40, utc(2026, 12, 1, 10))
    con.commit()
    refresh(path, now=utc(2026, 12, 2, 6))  # só passaram 6 h do fim de 1/12: avalia 30/11
    assert value("flights_macro_f1", scope="global", group="all") is None


def test_psi_detecta_deslocamento_face_a_referencia(con, path):
    for hour in range(8):  # referência: 1/12, distâncias 100 a 800
        add(con, 20, utc(2026, 12, 1, 10, hour), distance=100.0 + 100 * hour, tag="r")
    for hour in range(8):  # últimas 24 h: tudo muito mais longe
        add(con, 20, utc(2026, 12, 3, 10, hour), distance=3000.0 + 100 * hour, tag="c")
    con.commit()
    refresh(path, now=utc(2026, 12, 3, 18), reference_days=1)
    assert value("flights_feature_psi", feature="DISTANCE") > 0.25


def test_psi_de_companhia_e_origem(con, path):
    add(con, 100, utc(2026, 12, 1, 10), carrier="AA", tag="a")  # referência: 1/12 só AA
    add(con, 100, utc(2026, 12, 3, 10), carrier="ZZ", tag="b")  # últimas 24 h: só uma companhia nova
    con.commit()
    refresh(path, now=utc(2026, 12, 3, 18), reference_days=1)
    assert value("flights_feature_psi", feature="OP_UNIQUE_CARRIER") > 0.25
    assert value("flights_feature_psi", feature="ORIGIN") == pytest.approx(0, abs=1e-9)  # sempre JFK
    assert value("flights_feature_psi", feature="CRS_ELAPSED_TIME") is None  # já não se vigia


def test_previsoes_sem_label_ha_mais_de_12_horas(con, path):
    add(con, 30, utc(2026, 12, 1, 10))  # com label
    for i in range(10):  # sem label
        con.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?,?)",
                    (f"x{i}", 0, "live", utc(2026, 12, 1, 11).isoformat(), "m", "{}", "on_time"))
    con.commit()
    refresh(path, now=utc(2026, 12, 2, 12))  # a janela é 1/12 00:00 a 2/12 00:00
    assert value("flights_unlabelled", janela="12-36 h") == 10
    assert value("flights_unlabelled_share", janela="12-36 h") == pytest.approx(10 / 40)


def test_psi_sem_um_dia_depois_da_referencia_nao_publica(con, path):
    add(con, 40, utc(2026, 12, 1, 10))
    con.commit()
    refresh(path, now=utc(2026, 12, 1, 20), reference_days=2)
    assert value("flights_feature_psi", feature="DISTANCE") is None
