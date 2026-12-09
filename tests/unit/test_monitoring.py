import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from flight_delay.monitoring.data import DAILY, confusion_counts
from flight_delay.monitoring.drift import psi, psi_categories, psi_level
from flight_delay.monitoring.quality import CLASSES, macro_f1_from_counts
from flight_delay.serving.storage import TABLES

RNG = np.random.default_rng(0)


def test_psi_igual_a_si_proprio_e_zero():
    x = RNG.normal(size=5000)
    assert psi(x, x) < 1e-6


def test_psi_distribuicao_deslocada_e_grande():
    x = RNG.normal(size=5000)
    assert psi(x, x + 2) > 0.25


def test_psi_mesma_distribuicao_e_estavel():
    assert psi(RNG.normal(size=5000), RNG.normal(size=5000)) < 0.1


def test_psi_valores_fora_da_referencia_nao_partem():
    assert psi([1, 2, 3, 4, 5] * 20, [100, 200]) > 0.25


def test_psi_ignora_nan_e_trata_vazios():
    assert psi([1, 2, 3, np.nan] * 10, [1, 2, 3] * 10) < 0.1
    assert np.isnan(psi([], [1, 2]))
    assert np.isnan(psi([5, 5, 5], [1, 2]))  # referência constante


def categorias(**contagens):
    return pd.Series(contagens, dtype="float64")


def test_psi_categorias_conta_feita_a_mao():
    # AA 20 -> 35 %, DL 20 -> 10 %, UA 20 -> 15 %, resto igual: 0,15*ln(1,75) + 0,10*ln(2) + 0,05*ln(4/3)
    antes = categorias(AA=20, DL=20, UA=20, WN=40)
    agora = categorias(AA=35, DL=10, UA=15, WN=40)
    assert psi_categories(antes, agora) == pytest.approx(0.15 * np.log(1.75) + 0.10 * np.log(2) + 0.05 * np.log(4 / 3))
    assert psi_categories(antes, antes) == 0
    assert psi_categories(antes, agora * 7) == pytest.approx(psi_categories(antes, agora))  # só contam as proporções


def test_psi_categorias_valor_novo_faz_subir_e_raros_juntam_se():
    antes = categorias(AA=50, DL=50)
    assert psi_categories(antes, categorias(AA=30, DL=30, ZZ=40)) > 0.25  # companhia nova com peso
    ruido = psi_categories(categorias(AA=500, DL=500, X1=1), categorias(AA=500, DL=500, X2=1))
    assert ruido < 0.01  # dois valores raros diferentes juntam-se em «outros»
    assert np.isnan(psi_categories(antes, categorias()))


def test_psi_level():
    assert [psi_level(v) for v in (0.05, 0.2, 0.5, float("nan"))] == [
        "estável", "moderado", "grande", "desconhecido"]


def counts_of(true, pred, **extra):
    # Tabela de contagens (como a do SQL) a partir de listas de labels e previsões 
    df = pd.DataFrame({"window": "w", "label": true, "prediction": pred, **extra})
    return df.groupby(list(df.columns)).size().rename("n").reset_index()


def f1(true, pred):
    return macro_f1_from_counts(counts_of(true, pred), min_support=1)["macro_f1"].iloc[0]


def test_macro_f1_conta_feita_a_mao():
    true = ["on_time", "on_time", "moderate_delay", "moderate_delay", "severe_delay", "severe_delay"]
    pred = ["on_time", "moderate_delay", "moderate_delay", "moderate_delay", "severe_delay", "on_time"]
    # F1: on_time 2*1/4, moderate 2*2/5, severe 2*1/3
    assert f1(true, pred) == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)


def test_macro_f1_igual_ao_sklearn():
    f1_score = pytest.importorskip("sklearn.metrics").f1_score
    true = RNG.choice(CLASSES, 500, p=[0.7, 0.2, 0.1])
    pred = np.where(RNG.random(500) < 0.6, true, RNG.choice(CLASSES, 500))
    assert f1(true, pred) == pytest.approx(f1_score(true, pred, average="macro", labels=list(CLASSES)))


def test_macro_f1_classe_em_falta_conta_zero():
    assert f1(["on_time"] * 4, ["on_time"] * 4) == pytest.approx(1 / 3)


def test_f1_por_grupo_apanha_degradacao_escondida_no_global():
    # AA perfeita (900 voos), BB sempre errada (100 voos): o global parece bom
    true = ["on_time", "moderate_delay", "severe_delay"] * 335
    df = pd.DataFrame({"carrier": ["AA"] * 900 + ["BB"] * 100 + ["CC"] * 5, "label": true})
    df["prediction"] = df["label"]
    df.loc[df.carrier == "BB", "prediction"] = "severe_delay"
    df.loc[(df.carrier == "BB") & (df.label == "severe_delay"), "prediction"] = "on_time"
    counts = counts_of(df.label, df.prediction, carrier=df.carrier)

    result = macro_f1_from_counts(counts).set_index("carrier")
    assert "CC" not in result.index  # só 5 voos
    assert result.loc["AA", "macro_f1"] == 1.0
    assert result.loc["BB", "macro_f1"] < 0.5
    assert macro_f1_from_counts(counts.iloc[:0]).empty


# ---- leitura do monitoring.db (contagem em SQL) ----

@pytest.fixture
def db(tmp_path):
    path = tmp_path / "monitoring.db"
    con = sqlite3.connect(path)
    con.executescript(TABLES)
    aa = json.dumps({"OP_UNIQUE_CARRIER": "AA", "ORIGIN": "JFK"})
    bb = json.dumps({"OP_UNIQUE_CARRIER": "BB", "ORIGIN": "LAX"})
    pred = [  # (request, pos, mode, hora, voo, previsão)
        ("r1", 0, "live", "2026-12-01T10:05:00+00:00", aa, "on_time"),
        ("r1", 1, "live", "2026-12-01T10:05:00+00:00", bb, "severe_delay"),
        ("r2", 0, "live", "2026-12-01T11:10:00+00:00", aa, "on_time"),
        ("r3", 0, "live", "2026-12-01T11:20:00+00:00", aa, "on_time"),  # sem label ainda
        ("r4", 0, "sandbox", "2026-12-01T11:30:00+00:00", aa, "on_time"),
    ]
    con.executemany("INSERT INTO predictions VALUES (?,?,?,?,'m',?,?)", pred)
    labels = [("r1", 0, "live", "x", "on_time"), ("r1", 1, "live", "x", "on_time"),
              ("r2", 0, "live", "x", "on_time"), ("r4", 0, "sandbox", "x", "on_time")]
    con.executemany("INSERT INTO labels VALUES (?,?,?,?,?,'{}')", labels)
    con.commit()
    con.close()
    return path


def test_contagem_so_do_que_tem_label_e_do_modo(db):
    counts = confusion_counts(db)
    assert counts["n"].sum() == 3  # r3 sem label, r4 é sandbox
    assert str(counts["window"].dt.tz) == "UTC"
    assert confusion_counts(db, mode="sandbox")["n"].sum() == 1


def test_contagem_nao_escreve_na_base_de_dados(db):
    confusion_counts(db)
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 5


def test_f1_por_janela_grupo_e_dia(db):
    by_hour = macro_f1_from_counts(confusion_counts(db), min_support=1)
    assert list(by_hour["n"]) == [2, 1]  # 10h: r1 (2 voos); 11h: r2
    by_carrier = macro_f1_from_counts(confusion_counts(db, group="OP_UNIQUE_CARRIER"), min_support=1)
    assert sorted(by_carrier["OP_UNIQUE_CARRIER"]) == ["AA", "AA", "BB"]
    assert list(macro_f1_from_counts(confusion_counts(db, window=DAILY), min_support=1)["n"]) == [3]
    assert macro_f1_from_counts(confusion_counts(db)).empty  # min_support por omissão = 30


def test_agrupar_por_campo_desconhecido_e_recusado(db):
    with pytest.raises(ValueError):
        confusion_counts(db, group="flight; DROP TABLE predictions")
