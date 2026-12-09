"""
finetune_v8.py

Otimização de hiperparâmetros do XGBoost (Optuna + TimeSeriesSplit) com o pré-processamento v8
(igual ao da v4: TargetEncoder em todas as categóricas) e SEM pesos por classe.
Também otimiza o smooth do TargetEncoder.

Limiar de confiança da classe 0 (on_time_threshold): prevê-se on_time (0) só se P(0) >= limiar;
caso contrário, a classe de atraso mais provável (1 ou 2). Com limiar >= 0.5, a classe 0 só é
prevista quando é a mais votada. Em cada trial testam-se os limiares 0.50, 0.55, ..., 0.90 com as
probabilidades dos mesmos folds (o limiar não altera o modelo, por isso não custa treinar de novo).
A nota do trial é o melhor F1-macro (média dos folds) entre esses limiares. Cada trial guarda
também o F1-macro com o argmax (comparável com a v4-v7), as métricas por classe com o melhor
limiar e a tabela precisão/cobertura da classe 0 por limiar (user attrs).
No fim, os melhores parâmetros e o limiar do melhor trial são guardados em best_params_v8.json,
que o train.py lê (python train.py v8).

Correr a partir de qualquer pasta com:  python src/flight_delay/training/finetuning/finetune_v8.py
Variáveis de ambiente opcionais:
  DATA_PATH   caminho do dataset (por omissão <raiz>/data/dataset_completo.v2.parquet)
  XGB_DEVICE  'cuda' (omissão) ou 'cpu'
  N_TRIALS    nº de trials a correr nesta execução (omissão 10)

"""

import gc
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent      # .../training/finetuning
TRAINING_DIR = BASE_DIR.parent                   # .../training
REPO_ROOT = TRAINING_DIR.parents[2]
# O pacote preprocessing está em training/: torná-lo importável a partir desta subpasta
sys.path.insert(0, str(TRAINING_DIR))

from preprocessing.preprocessing_v8 import (  # noqa: E402 (precisa do sys.path acima)
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
    load_dataset,
    prepare_data,
)


def version_from_filename(path: str | Path) -> str:
    """Extrai a versão do nome do ficheiro (ex.: 'finetune_v2.py' -> 'v2')."""
    match = re.search(r"_(v\d+)$", Path(path).stem)
    if match is None:
        raise ValueError(f"O ficheiro '{Path(path).name}' não segue o padrão '<nome>_v<N>.py'")
    return match.group(1)


# A versão vem do nome do ficheiro: estudo do Optuna e JSON de parâmetros ficam alinhados com o train.py
VERSION = version_from_filename(__file__)
BEST_PARAMS_PATH = TRAINING_DIR / "best_params" / f"best_params_{VERSION}.json"

# Estudo próprio por versão: trials feitos com outras features não se misturam com estes
STORAGE = f"sqlite:///{(REPO_ROOT / 'bts_xgboost_optimization.db').as_posix()}"
STUDY_NAME = f"xgboost_timeseries_f1_{VERSION}"

N_SPLITS = 4
N_TRIALS = int(os.environ.get("N_TRIALS", 10))
# GPU por omissão para acelerar a pesquisa; os parâmetros encontrados servem igualmente para o
# treino final em CPU (train.py). Usar XGB_DEVICE=cpu numa máquina sem GPU.
DEVICE = os.environ.get("XGB_DEVICE", "cuda")

# Limiares de confiança da classe 0 a testar em cada trial: 0.50, 0.55, ..., 0.90
THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(9)]

# Nomes das classes do TARGET (0/1/2), para as métricas por classe
CLASS_NAMES = ["on_time", "moderate_delay", "severe_delay"]
N_CLASSES = len(CLASS_NAMES)

# Trials postos na fila no início, para terem pontos de comparação conhecidos:
# 1) o melhor trial da v4 (trial 52, F1 0.3854 com argmax);
# 2) o melhor trial da v7 (trial 30) sem os pesos por classe.
# min_child_weight e gamma não existiam nesses trials: levam os valores (quase) por omissão do
# XGBoost (1 e 0); sem eles o Optuna sorteava-os e os trials deixavam de ser comparáveis.
NEUTRAL_EXTRAS = {"min_child_weight": 1.0, "gamma": 0.001}
V4_BEST = {"n_estimators": 250, "max_depth": 16, "learning_rate": 0.45, "subsample": 0.33,
           "colsample_bytree": 0.35, "reg_alpha": 0.0728, "reg_lambda": 0.0899, "smooth": 210.39}
V7_BEST_NO_WEIGHTS = {"n_estimators": 850, "max_depth": 4, "learning_rate": 0.1205,
                      "subsample": 0.409, "colsample_bytree": 0.6644, "reg_alpha": 0.0059,
                      "reg_lambda": 0.2025, "smooth": 3.8131}
INITIAL_TRIALS = [
    {**V4_BEST, **NEUTRAL_EXTRAS},
    {**V7_BEST_NO_WEIGHTS, **NEUTRAL_EXTRAS},
]


# ==============================================================================
# 1. DADOS
# ==============================================================================

def resolve_data_path() -> Path:
    env_path = os.environ.get("DATA_PATH")
    if env_path:
        return Path(env_path)
    return REPO_ROOT / "data" / "dataset_completo.v2.parquet"


def select_dev(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fica só com o período de desenvolvimento (2022 e 1.º semestre de 2023); os últimos 6 meses
    de 2023 são o teste cego final e nunca entram no fine-tune.
    ATENÇÃO: tem de coincidir com o corte do split_data do train.py.
    O df já vem por ordem cronológica do prepare_data e a máscara mantém essa ordem
    (o TimeSeriesSplit depende dela).
    """
    mask_dev = (df["YEAR"] == 2022) | ((df["YEAR"] == 2023) & (df["MONTH"] <= 6))
    return df.loc[mask_dev].reset_index(drop=True)


def load_dev_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    t0 = time.time()
    # As features de histórico são calculadas sobre o dataset completo antes do corte:
    # cada valor só usa voos que já tinham aterrado, por isso não há fuga entre folds.
    df = prepare_data(load_dataset(path), treino=True)
    df_dev = select_dev(df)
    del df   # o dataset completo (com o período de teste) já não é preciso
    print(f"Pré-processamento concluído em {time.time() - t0:.0f}s")

    y_dev = df_dev[TARGET_COLUMN]
    # Só as colunas que o modelo usa: o ColumnTransformer descartava as outras de qualquer forma
    # (ex.: ORIGIN, com ~10M strings, ocupa muita memória sem nunca chegar ao modelo)
    X_dev = df_dev[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    return X_dev, y_dev


# ==============================================================================
# 2. DECISÃO POR LIMIAR E MÉTRICAS (a partir da matriz de confusão)
# ==============================================================================

def predict_with_threshold(proba: np.ndarray, threshold: float) -> np.ndarray:
    """on_time (0) só se P(0) >= limiar; senão a classe de atraso (1 ou 2) mais provável."""
    return np.where(proba[:, 0] >= threshold, 0, 1 + proba[:, 1:].argmax(axis=1))


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Matriz de confusão 3x3 (linhas = classe real, colunas = classe prevista)."""
    return np.bincount(y_true * N_CLASSES + y_pred, minlength=N_CLASSES ** 2).reshape(N_CLASSES, N_CLASSES)


def class_metrics(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precisão, recall e F1 de cada classe (0 se não há previsões/exemplos dessa classe)."""
    tp = np.diag(cm).astype(float)
    predicted, actual = cm.sum(axis=0), cm.sum(axis=1)
    precision = np.divide(tp, predicted, out=np.zeros(N_CLASSES), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros(N_CLASSES), where=actual > 0)
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros(N_CLASSES), where=total > 0)
    return precision, recall, f1


def macro_f1(cm: np.ndarray) -> float:
    return float(class_metrics(cm)[2].mean())


def _round(value: float) -> float | None:
    return None if np.isnan(value) else round(float(value), 4)


def evaluate_fold(y_true: np.ndarray, proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Matrizes de confusão de um fold: com argmax e com cada limiar (THRESHOLDS)."""
    cm_argmax = confusion(y_true, proba.argmax(axis=1))
    cm_thresholds = np.stack([confusion(y_true, predict_with_threshold(proba, t)) for t in THRESHOLDS])
    return cm_argmax, cm_thresholds


def summarize_trial(trial: optuna.Trial, fold_argmax: list, fold_thresholds: list) -> float:
    """Escolhe o melhor limiar (média dos folds), guarda as métricas no trial e devolve a nota."""
    cm_thr = np.stack(fold_thresholds)                              # folds x limiares x 3 x 3
    f1_by_threshold = np.array([[macro_f1(cm) for cm in fold] for fold in cm_thr]).mean(axis=0)
    best = int(f1_by_threshold.argmax())

    trial.set_user_attr("on_time_threshold", THRESHOLDS[best])
    trial.set_user_attr("f1_macro_argmax", round(float(np.mean([macro_f1(cm) for cm in fold_argmax])), 4))

    # Precisão, recall e F1 por classe com o melhor limiar (média dos folds)
    per_class = np.mean([np.vstack(class_metrics(fold[best])) for fold in cm_thr], axis=0)
    for row, metric in enumerate(("precision", "recall", "f1")):
        for col, name in enumerate(CLASS_NAMES):
            trial.set_user_attr(f"{metric}_{name}", round(float(per_class[row, col]), 4))

    # Tabela por limiar: F1-macro e precisão/cobertura da classe 0 (precisão vazia = ninguém previsto)
    table = {}
    for i, t in enumerate(THRESHOLDS):
        precisions = [cm[0, 0] / cm[:, 0].sum() if cm[:, 0].sum() else np.nan for cm in cm_thr[:, i]]
        coverage = [cm[:, 0].sum() / cm.sum() for cm in cm_thr[:, i]]
        table[f"{t:.2f}"] = {
            "f1_macro": _round(f1_by_threshold[i]),
            "precision_on_time": _round(np.nan if np.isnan(precisions).all() else np.nanmean(precisions)),
            "coverage_on_time": _round(np.mean(coverage)),
        }
    trial.set_user_attr("threshold_table", table)
    return float(f1_by_threshold[best])


# ==============================================================================
# 3. FUNÇÃO OBJETIVO COM TIMESERIESSPLIT E XGBOOST
# ==============================================================================

def make_objective(X_dev: pd.DataFrame, y_dev: pd.Series, n_splits: int = N_SPLITS, device: str = DEVICE):
    tscv = TimeSeriesSplit(n_splits=n_splits)

    def objective(trial: optuna.Trial) -> float:
        params = {
            # Espaço largo: sem pesos, o óptimo pode estar longe do da v7 (árvores rasas), por isso
            # a profundidade e o learning_rate cobrem também os valores da v4 (depth 16, lr 0.45).
            "n_estimators": trial.suggest_int("n_estimators", 100, 2000, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 16),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.5, log=True),
            "subsample": trial.suggest_float("subsample", 0.2, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            # Novos na v8: suavizam as probabilidades (folhas com poucos exemplos / ganho mínimo por corte)
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
            "gamma": trial.suggest_float("gamma", 1e-3, 5.0, log=True),
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "random_state": 42,
            "tree_method": "hist",
            "n_jobs": -1,
            "device": device,
        }
        # Parâmetro do TargetEncoder (pré-processador), não do XGBoost: fica fora do params.
        # Valores baixos confiam na média de cada categoria; altos puxam-na para a média global.
        smooth = trial.suggest_float("smooth", 0.1, 1000.0, log=True)

        fold_argmax = []      # por fold: matriz de confusão com argmax
        fold_thresholds = []  # por fold: matrizes de confusão com cada limiar
        print(f"\n[Trial {trial.number + 1}] A iniciar avaliação com {n_splits} folds temporais...")

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X_dev)):
            t_fold_start = time.time()

            X_tr, y_tr = X_dev.iloc[train_idx], y_dev.iloc[train_idx]
            X_va, y_va = X_dev.iloc[val_idx], y_dev.iloc[val_idx]

            # Pré-processador ajustado só no treino do fold atual (evita data leakage)
            preprocessor = build_preprocessor(smooth=smooth)
            # float32: o XGBoost converte para float32 internamente de qualquer forma, por isso os
            # resultados são os mesmos e evita-se ter uma cópia float64 em memória (~metade da RAM)
            # O TargetEncoder precisa do y_tr (e o fit_transform faz cross-fitting dentro do fold)
            X_tr_proc = preprocessor.fit_transform(X_tr, y_tr).astype(np.float32)
            X_va_proc = preprocessor.transform(X_va).astype(np.float32)

            model = XGBClassifier(**params)
            model.fit(X_tr_proc, y_tr)

            proba = model.predict_proba(X_va_proc)   # colunas: P(0), P(1), P(2)
            cm_argmax, cm_thr = evaluate_fold(y_va.to_numpy(dtype=np.int64), proba)
            fold_argmax.append(cm_argmax)
            fold_thresholds.append(cm_thr)

            f1_thr = [macro_f1(cm) for cm in cm_thr]
            print(f"  └─ Fold {fold + 1}/{n_splits} concluído em {time.time() - t_fold_start:.1f}s"
                  f" | F1-macro argmax: {macro_f1(cm_argmax):.4f}")
            print("       F1-macro por limiar: " + " | ".join(f"{t:.2f}: {f:.3f}" for t, f in zip(THRESHOLDS, f1_thr)))

            # Libertar as cópias deste fold antes do seguinte (RAM e memória da GPU)
            del X_tr, X_va, X_tr_proc, X_va_proc, model, preprocessor, proba
            gc.collect()

        # Melhor limiar e métricas guardados na study: consultáveis no optuna-dashboard e no trials_dataframe()
        return summarize_trial(trial, fold_argmax, fold_thresholds)

    return objective


# ==============================================================================
# 4. ESTUDO OPTUNA
# ==============================================================================

def format_elapsed(seconds: float) -> str:
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}h {minutes:02d}m {secs:02d}s"


def run_study(objective, n_trials: int = N_TRIALS, storage: str | None = STORAGE, study_name: str = STUDY_NAME) -> optuna.Study:
    optuna.logging.set_verbosity(optuna.logging.ERROR)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
    )
    # Seed diferente em cada execução (depende dos trials já feitos): reprodutível e, ao retomar
    # o estudo, não repete os parâmetros dos primeiros trials aleatórios
    study.sampler = optuna.samplers.TPESampler(seed=42 + len(study.trials))

    # Põe os trials iniciais na fila (ao retomar o estudo, os que já foram feitos não se repetem)
    for params in INITIAL_TRIALS:
        study.enqueue_trial(params, skip_if_exists=True)

    start = time.time()

    def trial_callback(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        trial_duration = trial.duration.total_seconds() if trial.duration else 0.0
        value = f"{trial.value:.4f}" if trial.value is not None else "falhou"
        print("─" * 70)
        print(
            f"[RESUMO TRIAL {trial.number + 1:03d}] "
            f"Score Médio: {value} | Melhor até agora: {study.best_value:.4f}\n"
            f"Duração deste Trial: {trial_duration:.1f}s | Tempo Total Decorrido: {format_elapsed(time.time() - start)}"
        )
        # Trials falhados não têm métricas guardadas
        if "on_time_threshold" in trial.user_attrs:
            print(f"Melhor limiar: {trial.user_attrs['on_time_threshold']:.2f} "
                  f"| F1-macro argmax: {trial.user_attrs['f1_macro_argmax']:.4f}")
            print("Recall médio por classe (melhor limiar): " + " | ".join(
                f"{c}: {trial.user_attrs[f'recall_{c}']:.3f}" for c in CLASS_NAMES))
        print("─" * 70)

    print("=" * 70)
    print(f"A iniciar otimização do estudo '{study_name}' ({n_trials} trials, device={DEVICE})...")
    print(f"Base de dados: {storage}")
    print(f"Podes acompanhar em tempo real com: optuna-dashboard {storage}")
    print("=" * 70)

    study.optimize(objective, n_trials=n_trials, callbacks=[trial_callback])

    print("\n" + "=" * 70)
    print("--- OTIMIZAÇÃO CONCLUÍDA COM SUCESSO ---")
    print(f"Tempo total gasto: {format_elapsed(time.time() - start)}")
    print(f"Melhor F1-Macro médio obtido: {study.best_value:.4f}")
    print("Melhores Hiperparâmetros:")
    for param, val in study.best_params.items():
        print(f"  • {param}: {val}")
    print(f"  • on_time_threshold: {study.best_trial.user_attrs['on_time_threshold']}")
    print("=" * 70)
    return study


def save_best_params(study: optuna.Study, path: Path = BEST_PARAMS_PATH) -> None:
    """Guarda os melhores parâmetros, mais o limiar do melhor trial, no JSON que o train.py lê."""
    best_params = {**study.best_params, "on_time_threshold": study.best_trial.user_attrs["on_time_threshold"]}
    with open(path, "w") as f:
        json.dump(best_params, f, indent=2)
    print(f"Melhores parâmetros guardados em {path}")


if __name__ == "__main__":
    X_dev, y_dev = load_dev_data(resolve_data_path())
    print(f"Total de registos para treino/validação no Optuna: {len(X_dev):,}")

    study = run_study(make_objective(X_dev, y_dev))
    save_best_params(study)
