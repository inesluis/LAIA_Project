# Qualidade do modelo com as labels reais: macro-F1 global e por grupo (companhia, aeroporto) 
import numpy as np
import pandas as pd

CLASSES = ("on_time", "moderate_delay", "severe_delay") 
def macro_f1_from_counts(counts, min_support=30):
    """macro-F1 de cada janela/grupo, a partir de `confusion_counts` (colunas label,
    prediction, n e as de agrupamento). Grupos com menos de `min_support` voos são
    ignorados: com poucos voos o F1 oscila demasiado para dizer alguma coisa."""
    keys = [c for c in counts.columns if c not in ("label", "prediction", "n")]
    rows = []
    for key, part in counts.groupby(keys):
        total = part["n"].sum()
        if total < min_support:
            continue
        f1 = []
        for c in CLASSES:  # classe sem voos nem previsões conta 0, como no sklearn
            tp = part.loc[(part.label == c) & (part.prediction == c), "n"].sum()
            denominator = part.loc[part.label == c, "n"].sum() + part.loc[part.prediction == c, "n"].sum()
            f1.append(2 * tp / denominator if denominator else 0.0)
        rows.append({**dict(zip(keys, key if isinstance(key, tuple) else (key,))),
                     "n": int(total), "macro_f1": float(np.mean(f1))})
    return pd.DataFrame(rows, columns=[*keys, "n", "macro_f1"])


def always_on_time_f1(counts):
    """macro-F1 de responder sempre on_time: a referência que o modelo tem de bater."""
    share = counts.loc[counts.label == "on_time", "n"].sum() / counts["n"].sum()
    return float(2 * share / (1 + share) / 3)  # só a classe on_time tem F1 > 0


def class_metrics(counts):
    """Precisão e recall de cada classe, somando todas as linhas de `counts`.
    {classe: (precisão, recall)}; NaN quando a classe não tem previsões (ou não tem voos reais)."""
    out = {}
    for c in CLASSES:
        tp = counts.loc[(counts.label == c) & (counts.prediction == c), "n"].sum()
        predicted = counts.loc[counts.prediction == c, "n"].sum()
        real = counts.loc[counts.label == c, "n"].sum()
        out[c] = (tp / predicted if predicted else float("nan"), tp / real if real else float("nan"))
    return out
