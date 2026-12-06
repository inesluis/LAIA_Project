# Qualidade do modelo com as labels reais: macro-F1 global e por grupo (companhia, aeroporto) 
import numpy as np
import pandas as pd

CLASSES = ("on_time", "moderate_delay", "severe_delay") 
def macro_f1(y_true, y_pred, classes=CLASSES):
    # Média do F1 das classes. Classe sem exemplos nem previsões conta 0, como no sklearn 
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    scores = []
    for c in classes:
        tp = np.sum((y_true == c) & (y_pred == c))
        denominator = np.sum(y_true == c) + np.sum(y_pred == c)
        scores.append(2 * tp / denominator if denominator else 0.0)
    return float(np.mean(scores)) 

def macro_f1_by_group(df, group, true="label", pred="prediction", min_support=30):
    # macro-F1 por valor de `group`. Grupos com menos de `min_support` voos são
    # ignorados: com poucos voos o F1 oscila demasiado para dizer alguma coisa 
    rows = [
        {group: key, "n": len(part), "macro_f1": macro_f1(part[true], part[pred])}
        for key, part in df.groupby(group)
        if len(part) >= min_support
    ]
    return pd.DataFrame(rows, columns=[group, "n", "macro_f1"]) 