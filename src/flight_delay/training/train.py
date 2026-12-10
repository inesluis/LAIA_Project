"""
Treino final de qualquer versão do modelo (substitui os train_v1.py ... train_v7.py).

A versão escolhe o pré-processamento (preprocessing/preprocessing_<versão>.py), o ficheiro de
best_params e o dataset. O resto do treino (split, pipeline, métricas, MLflow) é igual para todas.
Se o best_params tiver on_time_threshold (v8 em diante), o limiar da classe 0 fica dentro do
pipeline (threshold_model.py): o modelo registado e as métricas principais já o aplicam.

Uso:  python train.py v7
      DATA_PATH=<caminho.parquet> python train.py v4   (força outro dataset)
"""
import argparse
import importlib
import inspect
import json
import os
import re
from pathlib import Path
from types import ModuleType

import mlflow
import mlflow.sklearn
import numpy as np
from dotenv import load_dotenv
from mlflow.models import infer_signature
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# Módulo de topo (como o preprocessing.*): o pickle do modelo referencia
# threshold_model.OnTimeThresholdClassifier, e o ficheiro vai com o modelo (code_paths)
from threshold_model import OnTimeThresholdClassifier

BASE_DIR = Path(__file__).resolve().parent
THRESHOLD_MODEL_FILE = BASE_DIR / "threshold_model.py"

# Localmente lê <raiz>/.env. No Docker o .env não entra na imagem (.dockerignore) e as
# variáveis vêm do env_file do compose; o load_dotenv não sobrepõe variáveis já definidas.
load_dotenv(BASE_DIR.parents[2] / ".env")

# ---------------------------------------------------------------------
# VERSÕES
# ---------------------------------------------------------------------

# Por omissão, a versão vN usa best_params_vN.json e o dataset v2. Exceções:
# - v3: não teve finetune próprio, foi treinada com os parâmetros do finetune_v2
BEST_PARAMS_FROM = {"v3": "v2"}
# - v1: dataset sem as colunas usadas nas features de histórico da v2 em diante
DATASETS = {"v1": "dataset_completo.v1.parquet"}
DEFAULT_DATASET = "dataset_completo.v2.parquet"

# Parâmetros do best_params que não são do XGBoost
SMOOTH = "smooth"  # do TargetEncoder (pré-processamento v4 em diante)
CLASS_WEIGHT_ALPHA = "class_weight_alpha"  # expoente dos pesos por classe (v7)
ON_TIME_THRESHOLD = "on_time_threshold"  # limiar da classe 0, aplicado dentro do pipeline (v8)
NON_XGB_PARAMS = {SMOOTH, CLASS_WEIGHT_ALPHA, ON_TIME_THRESHOLD}


def version_from_filename(path: str | Path) -> str:
    """Extrai a versão do nome do ficheiro (ex.: 'preprocessing_v1.py' -> 'v1')."""
    match = re.search(r"_(v\d+)$", Path(path).stem)
    if match is None:
        raise ValueError(
            f"O ficheiro '{Path(path).name}' não segue o padrão '<nome>_v<N>.py'"
        )
    return match.group(1)


def load_preprocessing(version: str) -> ModuleType:
    """Importa preprocessing/preprocessing_<versão>.py."""
    if not (BASE_DIR / "preprocessing" / f"preprocessing_{version}.py").exists():
        raise ValueError(f"Não existe preprocessing_{version}.py para a versão '{version}'")
    return importlib.import_module(f"preprocessing.preprocessing_{version}")


def best_params_file_for(version: str) -> str:
    return f"best_params_{BEST_PARAMS_FROM.get(version, version)}.json"


# ---------------------------------------------------------------------
# MLFLOW
# ---------------------------------------------------------------------

# O servidor corre com --serve-artifacts: os artefactos são enviados por
# HTTP para o servidor, em vez de escritos num caminho local.
ARTIFACT_URI = "mlflow-artifacts:/"

# Localizações que apontam para o disco de quem corre o código (ex.: /mlflow,
# file:///mlflow). Dentro do container não existem nem têm permissão de escrita.
LOCAL_ARTIFACT_PREFIXES = ("/", "file:")

DEFAULT_EXPERIMENT_NAME = "flight_delay_prediction"


def _is_local(artifact_location: str) -> bool:
    return artifact_location.startswith(LOCAL_ARTIFACT_PREFIXES)


def _ensure_not_deleted(experiment) -> None:
    if experiment.lifecycle_stage == "deleted":
        raise RuntimeError(
            f"A experiência '{experiment.name}' foi apagada e continua no lixo "
            "do MLflow. Restaura-a na UI ou define outro MLFLOW_EXPERIMENT_NAME."
        )


def _create_experiment(name: str) -> str:
    mlflow.create_experiment(name, artifact_location=ARTIFACT_URI)
    print(f"Experiência '{name}' criada com armazenamento remoto de artefactos")
    return name


def get_or_create_experiment(name: str) -> str:
    """Devolve o nome da experiência a usar, criando-a se necessário.

    - Não existe -> cria-a com artefactos remotos.
    - Existe com artefactos remotos -> usa-a.
    - Existe com artefactos num caminho local -> usa (ou cria) '<nome>_remote'.
    """
    experiment = mlflow.get_experiment_by_name(name)

    if experiment is None:
        return _create_experiment(name)

    _ensure_not_deleted(experiment)

    if not _is_local(experiment.artifact_location):
        print(f"A usar a experiência existente '{name}'")
        return name

    fallback = f"{name}_remote"
    print(
        f"A experiência '{name}' guarda artefactos num caminho local "
        f"({experiment.artifact_location}). A usar '{fallback}'."
    )

    fallback_experiment = mlflow.get_experiment_by_name(fallback)

    if fallback_experiment is None:
        return _create_experiment(fallback)

    _ensure_not_deleted(fallback_experiment)

    if _is_local(fallback_experiment.artifact_location):
        raise RuntimeError(
            f"A experiência '{fallback}' também usa um caminho local "
            f"({fallback_experiment.artifact_location}). "
            "Define outro MLFLOW_EXPERIMENT_NAME."
        )

    return fallback


def setup_mlflow() -> None:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        # Falhar já, em vez de gravar tudo numa pasta mlruns/ local sem aviso
        raise RuntimeError(
            "MLFLOW_TRACKING_URI não está definida (ver .env.example)."
        )

    mlflow.set_tracking_uri(tracking_uri)

    experiment_name = os.environ.get(
        "MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT_NAME
    )
    mlflow.set_experiment(get_or_create_experiment(experiment_name))


# ---------------------------------------------------------------------
# HYPERPARAMETERS
# ---------------------------------------------------------------------


def load_params(best_params_file: str) -> dict:
    # Relativo ao script, e não à pasta de onde o script é corrido
    with open(BASE_DIR / "best_params" / best_params_file, "r") as f:
        return json.load(f)


def build_preprocessor(pp: ModuleType, best_params: dict):
    """Cria o pré-processador da versão, com o smooth do best_params se a versão o usar.

    - Pré-processamento com TargetEncoder (v4 em diante: build_preprocessor aceita smooth):
      usa o smooth do JSON; se o JSON não o tiver, usa 'auto' (o valor por omissão do
      TargetEncoder).
    - Pré-processamento sem TargetEncoder (v1-v3): chamado sem argumentos, como nos
      train_v1-v3. Se mesmo assim o JSON tiver smooth, os parâmetros vêm de um finetune
      de outra versão e o treino para, em vez de ignorar o valor sem avisar.
    """
    accepts_smooth = SMOOTH in inspect.signature(pp.build_preprocessor).parameters
    if accepts_smooth:
        return pp.build_preprocessor(smooth=best_params.get(SMOOTH, "auto"))
    if SMOOTH in best_params:
        raise ValueError(
            f"O best_params tem '{SMOOTH}', mas o {Path(pp.__file__).name} não tem "
            "TargetEncoder: os parâmetros não são desta versão."
        )
    return pp.build_preprocessor()


def fit_kwargs(pp: ModuleType, best_params: dict, y_train) -> dict:
    """Argumentos extra do fit: os pesos por classe, só se o best_params tiver alpha > 0.

    Sem alpha no JSON (v1-v6) ou com alpha = 0, o treino é sem pesos, como nos train_v1-v6.
    Os pesos são calculados com as frequências do treino e passados só ao classificador
    (o pipeline guardado não depende deles na inferência).
    """
    alpha = best_params.get(CLASS_WEIGHT_ALPHA, 0.0)
    if alpha <= 0:
        return {}
    if not hasattr(pp, "class_sample_weights"):
        raise ValueError(
            f"O best_params tem '{CLASS_WEIGHT_ALPHA}' = {alpha}, mas o "
            f"{Path(pp.__file__).name} não tem class_sample_weights."
        )
    return {"classifier__sample_weight": pp.class_sample_weights(y_train, alpha)}


# ---------------------------------------------------------------------
# DATA
# ---------------------------------------------------------------------


def resolve_data_path(version: str) -> Path:
    # DATA_PATH, se definido, força o dataset (ex.: testar outro ficheiro).
    env_path = os.environ.get("DATA_PATH")
    if env_path:
        return Path(env_path)
    # Senão, o dataset da versão em <raiz do repo>/data/ (no container: /app/data/).
    # BASE_DIR = <raiz>/src/flight_delay/training -> parents[2] = <raiz>
    return BASE_DIR.parents[2] / "data" / DATASETS.get(version, DEFAULT_DATASET)


def split_data(df):
    if "FLIGHTDATE" in df.columns:
        df = df.sort_values(by="FLIGHTDATE").reset_index(drop=True)
    elif {"YEAR", "MONTH", "DAYOFMONTH"}.issubset(df.columns):
        df = df.sort_values(by=["YEAR", "MONTH", "DAYOFMONTH"]).reset_index(drop=True)

    # Separar os últimos 6 meses de 2023 para o teste cego final
    mask_dev = (df["YEAR"] == 2022) | ((df["YEAR"] == 2023) & (df["MONTH"] <= 6))
    df_treino = df.loc[mask_dev].reset_index(drop=True)
    df_test = df.loc[~mask_dev].reset_index(drop=True)

    y_train = df_treino["TARGET"]
    X_train = df_treino.drop(columns=["TARGET"])
    X_test = df_test.drop(columns=["TARGET"])
    y_test = df_test["TARGET"]
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------
# TRAINING
# ---------------------------------------------------------------------


def class_percentages(y) -> dict:
    """Percentagem de cada classe (0-100), ordenada pela classe."""
    percentages = y.value_counts(normalize=True).sort_index() * 100
    return {str(cls): round(float(pct), 2) for cls, pct in percentages.items()}


def log_argmax_metrics(pipeline: Pipeline, X_test, y_test) -> None:
    """Só nas versões com limiar: F1, recall e precisão com argmax (prefixo argmax_), para
    comparar com as v1-v7 e ver o efeito do limiar. As métricas sem prefixo são as do
    modelo registado, ou seja, com o limiar."""
    y_pred = pipeline.predict_proba(X_test).argmax(axis=1)

    recall = recall_score(y_test, y_pred, average=None, zero_division=0)
    precision = precision_score(y_test, y_pred, average=None, zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro")

    mlflow.log_metric("argmax_accuracy", accuracy_score(y_test, y_pred))
    mlflow.log_metric("argmax_f1_macro", f1)
    for i, name in enumerate(("ontime", "moderate_delay", "severe_delay")):
        mlflow.log_metric(f"argmax_recall_{name}", recall[i])
        mlflow.log_metric(f"argmax_precision_{name}", precision[i])
    mlflow.log_dict(
        {"confusion_matrix": confusion_matrix(y_test, y_pred).tolist()},
        "confusion_matrix_argmax.json",
    )
    print(f"F1 Macro com argmax (sem limiar): {f1:.4f}")


def train(
    df,
    pp: ModuleType,
    version: str,
    best_params: dict,
    best_params_file: str,
    dataset_name: str,
):

    # preparação de dados
    df_prepared = pp.prepare_data(df=df, treino=True)
    # Libertar o dataset original: só funciona porque o __main__ não guarda outra referência
    del df

    X_train, X_test, y_train, y_test = split_data(df_prepared)
    # O split já criou cópias (X_train/X_test); o df preparado completo deixa de ser preciso
    del df_prepared

    xgb_params = {k: v for k, v in best_params.items() if k not in NON_XGB_PARAMS}

    # modelo
    model = XGBClassifier(
        **xgb_params,
        random_state=42,
        device="cpu",
        tree_method="hist",
        num_class=3,
        n_jobs=-1,
    )
    # v8 em diante: limiar da classe 0 dentro do pipeline (o modelo registado já o aplica)
    threshold = best_params.get(ON_TIME_THRESHOLD)
    if threshold is not None:
        model = OnTimeThresholdClassifier(model, threshold=threshold)

    # pipeline completo
    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor(pp, best_params)),
            ("classifier", model),
        ]
    )

    # Se houver uma exceção dentro do "with", o MLflow marca o run como FAILED
    # automaticamente ao sair do bloco.
    with mlflow.start_run(run_name=f"xgb_{version}"):
        try:
            # treino
            pipeline.fit(X_train, y_train, **fit_kwargs(pp, best_params, y_train))

            # previsão (com o limiar, se a versão o tiver)
            y_pred = pipeline.predict(X_test)

            # métricas
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="macro")
            recall = recall_score(y_test, y_pred, average=None, zero_division=0)
            precision = precision_score(y_test, y_pred, average=None, zero_division=0)
            report = classification_report(y_test, y_pred, output_dict=True)
            cm = confusion_matrix(y_test, y_pred)

            # logging
            mlflow.log_param("model_type", "XGBClassifier")
            mlflow.log_param("dataset_version", dataset_name)
            mlflow.log_param("train_version", version)
            mlflow.log_param("preprocessing_version", version_from_filename(pp.__file__))
            mlflow.log_param("best_params_file", best_params_file)

            mlflow.log_param("train_rows", len(X_train))
            mlflow.log_param("test_rows", len(X_test))
            mlflow.log_params(best_params)

            mlflow.log_dict(
                class_percentages(y_train), "class_distribution.json"
            )
            mlflow.log_dict(
                class_percentages(y_test), "class_distribution_test.json"
            )

            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("f1_macro", f1)

            mlflow.log_metric("recall_ontime", recall[0])
            mlflow.log_metric("recall_moderate_delay", recall[1])
            mlflow.log_metric("recall_severe_delay", recall[2])

            mlflow.log_metric("precision_ontime", precision[0])
            mlflow.log_metric("precision_moderate_delay", precision[1])
            mlflow.log_metric("precision_severe_delay", precision[2])

            mlflow.log_dict(report, "classification_report.json")
            mlflow.log_dict(
                {"confusion_matrix": cm.tolist()}, "confusion_matrix.json"
            )

            if threshold is not None:
                # Fração dos voos de teste em que se prevê "a horas" (a precisão desses é precision_ontime)
                mlflow.log_metric("coverage_ontime", float(np.mean(y_pred == 0)))
                log_argmax_metrics(pipeline, X_test, y_test)

            sample = X_train.sample(100, random_state=42)
            signature = infer_signature(sample, pipeline.predict(sample))

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="pipeline",
                registered_model_name=f"xgboost_{version}",
                signature=signature,
                input_example=X_train.head(3),
                # O pickle referencia threshold_model.OnTimeThresholdClassifier: o ficheiro
                # vai com o modelo e o MLflow põe-no no sys.path ao carregar
                code_paths=[str(THRESHOLD_MODEL_FILE)] if threshold is not None else None,
            )

            print(f"Accuracy: {accuracy:.4f}")
            print(f"F1 Macro: {f1:.4f}")

        except Exception as e:
            print(f"Erro durante o treino: {e}")
            # Tag em vez de param: não tem o limite de tamanho dos params
            mlflow.set_tag("training_failed", str(e)[:5000])
            raise

    return {
        "pipeline": pipeline,
        "accuracy": accuracy,
        "f1": f1,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Treino final de uma versão do modelo.")
    parser.add_argument("version", help="versão a treinar, ex.: v7")
    args = parser.parse_args()
    if not re.fullmatch(r"v\d+", args.version):
        parser.error(f"versão inválida '{args.version}' (esperado v<N>, ex.: v7)")
    return args


if __name__ == "__main__":
    version = parse_args().version
    # Antes do MLflow: uma versão inexistente falha já, sem criar nada no servidor
    pp = load_preprocessing(version)
    best_params_file = best_params_file_for(version)
    best_params = load_params(best_params_file)
    data_path = resolve_data_path(version)
    print(
        f"Versão {version}: {Path(pp.__file__).name}, {best_params_file}, {data_path.name}"
    )

    setup_mlflow()

    # Carregar e treinar sem guardar o dataset numa variável aqui: assim o "del df"
    # dentro do train() liberta mesmo a memória (~2-3 GB) durante o treino
    result = train(
        pp.load_dataset(path=data_path),
        pp,
        version,
        best_params,
        best_params_file,
        dataset_name=data_path.name,
    )

    print(result["accuracy"])
    print(result["f1"])
