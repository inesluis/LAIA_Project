import inspect
import json
import os
import re
from pathlib import Path

import mlflow
import mlflow.sklearn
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

from pipeline_steps.row_features import ROW_FEATURES, ROW_INPUT_COLUMNS, row_features_step
from preprocessing.preprocessing_v8 import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
    class_sample_weights,
    load_dataset,
    prepare_data,
)

BASE_DIR = Path(__file__).resolve().parent

# v8: o primeiro passo do pipeline (add_row_features) é código nosso. O pickle do modelo só
# guarda a referência 'pipeline_steps.row_features.add_row_features', por isso a pasta
# pipeline_steps/ vai dentro do modelo (code_paths do log_model). Ao carregar o modelo, o MLflow
# põe essa cópia no sys.path e o import funciona na serving, mesmo sem este repositório.
# O nome da pasta no artefacto tem de ser igual ao do import: 'pipeline_steps'.
MODEL_CODE_DIR = BASE_DIR / "pipeline_steps"

# Colunas que o modelo recebe: as numéricas que não são calculadas no pipeline, as de
# entrada do add_row_features e as categóricas. É também a assinatura do modelo no MLflow,
# ou seja, as colunas que a serving tem de enviar.
MODEL_INPUT_COLUMNS = list(dict.fromkeys(
    [c for c in NUMERIC_FEATURES if c not in ROW_FEATURES]
    + ROW_INPUT_COLUMNS
    + CATEGORICAL_FEATURES
))

# Localmente lê <raiz>/.env. No Docker o .env não entra na imagem (.dockerignore) e as
# variáveis vêm do env_file do compose; o load_dotenv não sobrepõe variáveis já definidas.
load_dotenv(BASE_DIR.parents[2] / ".env")


def version_from_filename(path: str | Path) -> str:
    """Extrai a versão do nome do ficheiro (ex.: 'train_v1.py' -> 'v1')."""
    match = re.search(r"_(v\d+)$", Path(path).stem)
    if match is None:
        raise ValueError(
            f"O ficheiro '{Path(path).name}' não segue o padrão '<nome>_v<N>.py'"
        )
    return match.group(1)


# Versões lidas dos próprios ficheiros, para não haver strings a dessincronizar.
# A do preprocessing vem do módulo de onde build_preprocessor foi importado.
TRAIN_VERSION = version_from_filename(__file__)
PREPROCESSING_VERSION = version_from_filename(inspect.getfile(build_preprocessor))

# Definir o nome do ficheiro de best_params
# v8 = mesmo modelo que a v7 (muda onde se calculam as features por linha e a precisão das
# somas do histórico), por isso usa os mesmos parâmetros. As métricas devem ficar muito
# próximas das da v7 (não exatamente iguais, por causa da correção para float64).
best_params_file = "best_params_v7.json"

# ---------------------------------------------------------------------
# MLFLOW
# ---------------------------------------------------------------------

# O servidor corre com --serve-artifacts: os artefactos são enviados por
# HTTP para o servidor, em vez de escritos num caminho local.
ARTIFACT_URI = "mlflow-artifacts:/"

# Localizações que apontam para o disco de quem corre o código (ex.: /mlflow,
# file:///mlflow). Dentro do container não existem nem têm permissão de escrita.
LOCAL_ARTIFACT_PREFIXES = ("/", "file:")

DEFAULT_EXPERIMENT_NAME = "flight-delay-prediction"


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


def load_params() -> dict:
    # Relativo ao script, e não à pasta de onde o script é corrido
    with open(BASE_DIR / "best_params" / best_params_file, "r") as f:
        return json.load(f)


# ---------------------------------------------------------------------
# DATA
# ---------------------------------------------------------------------


def resolve_data_path() -> Path:
    # No container vem do DATA_PATH. Localmente, usa <raiz do repo>/data/.
    env_path = os.environ.get("DATA_PATH")
    if env_path:
        return Path(env_path)
    # BASE_DIR = <raiz>/src/flight_delay/training -> parents[2] = <raiz>
    return BASE_DIR.parents[2] / "data" / "dataset_completo.v2.parquet"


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
    # v8: só as colunas que o modelo recebe (em vez de todas menos o TARGET). Assim o fit,
    # a assinatura e o input_example do MLflow têm exatamente as colunas que a serving envia.
    X_train = df_treino[MODEL_INPUT_COLUMNS]
    X_test = df_test[MODEL_INPUT_COLUMNS]
    y_test = df_test["TARGET"]
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------
# TRAINING
# ---------------------------------------------------------------------


def class_percentages(y) -> dict:
    """Percentagem de cada classe (0-100), ordenada pela classe."""
    percentages = y.value_counts(normalize=True).sort_index() * 100
    return {str(cls): round(float(pct), 2) for cls, pct in percentages.items()}


def train(df, best_params: dict, dataset_name: str):

    # preparação de dados
    df_prepared = prepare_data(df=df, treino=True)
    # Libertar o dataset original: só funciona porque o __main__ não guarda outra referência
    del df

    X_train, X_test, y_train, y_test = split_data(df_prepared)
    # O split já criou cópias (X_train/X_test); o df preparado completo deixa de ser preciso
    del df_prepared

    # O smooth é do TargetEncoder (pré-processador); o resto é do XGBoost.
    # Sem smooth no JSON (ex.: parâmetros de uma versão sem TargetEncoder) usa-se o 'auto'.
    smooth = best_params.get("smooth", "auto")
    # v7: expoente dos pesos por classe (sem ele no JSON, 0 = sem pesos, como na v4)
    alpha = best_params.get("class_weight_alpha", 0.0)
    non_xgb_params = {"smooth", "class_weight_alpha"}
    xgb_params = {k: v for k, v in best_params.items() if k not in non_xgb_params}

    # modelo
    model = XGBClassifier(
        **xgb_params,
        random_state=42,
        device="cpu",
        tree_method="hist",
        num_class=3,
        n_jobs=-1,
    )

    # pipeline completo
    pipeline = Pipeline(
        [
            # v8: features por linha dentro do pipeline (ver MODEL_CODE_DIR)
            ("row_features", row_features_step()),
            ("preprocessor", build_preprocessor(smooth=smooth)),
            ("classifier", model),
        ]
    )

    # Se houver uma exceção dentro do "with", o MLflow marca o run como FAILED
    # automaticamente ao sair do bloco.
    with mlflow.start_run(run_name=f"xgb_{TRAIN_VERSION}"):
        try:
            # treino: pesos calculados com as frequências do treino e passados só ao
            # classificador (o pipeline guardado não depende deles na inferência)
            pipeline.fit(
                X_train,
                y_train,
                classifier__sample_weight=class_sample_weights(y_train, alpha),
            )

            # previsão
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
            mlflow.log_param("train_version", TRAIN_VERSION)
            mlflow.log_param("preprocessing_version", PREPROCESSING_VERSION)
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

            sample = X_train.sample(100, random_state=42)
            signature = infer_signature(sample, pipeline.predict(sample))

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="pipeline",
                registered_model_name=f"xgboost_{TRAIN_VERSION}",
                signature=signature,
                input_example=X_train.head(3),
                # copia pipeline_steps/ para <artefacto>/code/pipeline_steps/; no load_model
                # o MLflow põe <artefacto>/code no sys.path antes de abrir o pickle.
                # Só esta pasta: o preprocessing não vai (importa o airportsdata e não é
                # preciso para prever).
                code_paths=[str(MODEL_CODE_DIR)],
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


if __name__ == "__main__":
    setup_mlflow()

    data_path = resolve_data_path()
    best_params = load_params()

    # Carregar e treinar sem guardar o dataset numa variável aqui: assim o "del df"
    # dentro do train() liberta mesmo a memória (~2-3 GB) durante o treino
    result = train(
        load_dataset(path=data_path), best_params, dataset_name=data_path.name
    )

    print(result["accuracy"])
    print(result["f1"])
