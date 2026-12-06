import numpy as np
import pandas as pd
import pytest

from flight_delay.monitoring.drift import psi, psi_level
from flight_delay.monitoring.quality import CLASSES, macro_f1, macro_f1_by_group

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


def test_psi_level():
    assert [psi_level(v) for v in (0.05, 0.2, 0.5, float("nan"))] == [
        "estável", "moderado", "grande", "desconhecido"]


def test_macro_f1_conta_feita_a_mao():
    true = ["on_time", "on_time", "moderate_delay", "moderate_delay", "severe_delay", "severe_delay"]
    pred = ["on_time", "moderate_delay", "moderate_delay", "moderate_delay", "severe_delay", "on_time"]
    # F1: on_time 2*1/4, moderate 2*2/5, severe 2*1/3
    assert macro_f1(true, pred) == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)


def test_macro_f1_igual_ao_sklearn():
    f1_score = pytest.importorskip("sklearn.metrics").f1_score
    true = RNG.choice(CLASSES, 500, p=[0.7, 0.2, 0.1])
    pred = np.where(RNG.random(500) < 0.6, true, RNG.choice(CLASSES, 500))
    assert macro_f1(true, pred) == pytest.approx(f1_score(true, pred, average="macro", labels=list(CLASSES)))


def test_macro_f1_classe_em_falta_conta_zero():
    assert macro_f1(["on_time"] * 4, ["on_time"] * 4) == 1 / 3


def test_f1_por_grupo_apanha_degradacao_escondida_no_global():
    # AA perfeita (900 voos), BB sempre errada (100 voos): o global parece bom
    df = pd.DataFrame({
        "carrier": ["AA"] * 900 + ["BB"] * 100 + ["CC"] * 5,
        "label": ["on_time", "moderate_delay", "severe_delay"] * 335,
    })
    df["prediction"] = df["label"]
    df.loc[df.carrier == "BB", "prediction"] = "severe_delay"
    df.loc[(df.carrier == "BB") & (df.label == "severe_delay"), "prediction"] = "on_time"

    result = macro_f1_by_group(df, "carrier").set_index("carrier")
    assert "CC" not in result.index  # só 5 voos
    assert result.loc["AA", "macro_f1"] == 1.0
    assert result.loc["BB", "macro_f1"] < 0.5
    assert macro_f1_by_group(df.iloc[:0], "carrier").empty
