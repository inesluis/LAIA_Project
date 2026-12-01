"""Registry operations for the flight-delay deployment workflow (MLflow on VM1)."""
import hashlib
import json
import os
import re
import sys


def version_uri(name, version):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or not re.fullmatch(r"[1-9][0-9]*", version):
        raise ValueError("Indica o nome registado e uma versão numérica positiva.")
    return f"models:/{name}/{version}"


def resolve(client, uri, environment):
    """Pin registry aliases to the actual numeric version before starting the API."""
    match = re.fullmatch(r"models:/([A-Za-z0-9_.-]+)([/@])([^/@]+)", uri)
    if not match:
        raise ValueError("MODEL_URI deve identificar uma versão ou alias do Model Registry.")
    name, separator, identifier = match.groups()
    alias = {"staging": "staging", "production": "champion"}[environment]
    aliases = client.get_registered_model(name).aliases
    if alias in aliases:
        return version_uri(name, str(aliases[alias]))
    if separator == "@":
        return version_uri(name, str(client.get_model_version_by_alias(name, identifier).version))
    return version_uri(name, identifier)


def validation(name, candidate, reference, path):
    import mlflow.pyfunc
    import pandas as pd
    from sklearn.metrics import f1_score, recall_score
    from flight_delay.serving.app import NUMERIC_TO_LABEL, VALID_LABELS
    from flight_delay.serving.features import build_features
    from flight_delay.serving.schemas import FlightRecord

    versions = dict.fromkeys((candidate, reference))
    models = {v: mlflow.pyfunc.load_model(version_uri(name, v)) for v in versions}
    digest = hashlib.sha256()
    truth, flights = [], []
    predictions = {v: [] for v in versions}

    def predict_batch():
        frame = build_features(pd.DataFrame(flights))
        for v, model in models.items():
            raw = [str(x) for x in model.predict(frame)]
            labels = [NUMERIC_TO_LABEL.get(x, x) for x in raw]
            if len(labels) != len(flights) or not set(labels) <= VALID_LABELS:
                raise ValueError(f"Resultados de inferência inválidos na versão {v}.")
            predictions[v].extend(labels)
        flights.clear()

    with open(path, "rb") as source:
        for line in source:
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            if row["label"] not in VALID_LABELS:
                raise ValueError("Classe desconhecida na janela de validação.")
            truth.append(row["label"])
            flights.append(FlightRecord.model_validate(row["flight"]).model_dump())
            if len(flights) == 512:
                predict_batch()
    if flights:
        predict_batch()
    if set(truth) != VALID_LABELS:
        raise ValueError("Escolhe uma janela de validação com exemplos das três classes.")

    metrics = {}
    for v, labels in predictions.items():
        metrics[v] = {
            "f1_macro": float(f1_score(truth, labels, average="macro")),
            "recall_severe_delay": float(recall_score(
                truth, labels, labels=["severe_delay"], average=None, zero_division=0
            )[0]),
        }
    evidence = {
        "candidate": candidate, "reference": reference, "sha": os.environ["GITHUB_SHA"],
        "validation_sha256": digest.hexdigest(), "rows": len(truth), "metrics": metrics,
    }
    if any(metrics[candidate][key] < value for key, value in metrics[reference].items()):
        raise ValueError(f"A candidata regrediu na validação. {json.dumps(evidence)}")
    return evidence


def check_production(client, name, candidate, reference, sha, previous_uri, has_previous):
    aliases = client.get_registered_model(name).aliases
    if str(aliases.get("staging", "")) != candidate:
        raise ValueError("Esta versão já não é a candidata de staging.")
    version = client.get_model_version(name, candidate)
    evidence = json.loads(version.tags.get("promotion.staging", "{}"))
    if (evidence.get("candidate"), evidence.get("reference"), evidence.get("sha")) != (
        candidate, reference, sha
    ):
        raise ValueError("Falta a validação em staging para esta versão, referência e imagem.")
    champion = aliases.get("champion")
    if champion is not None and str(champion) != reference:
        raise ValueError(f"O champion atual é {champion}. Repete a comparação com essa versão.")
    if has_previous and previous_uri != version_uri(name, reference):
        raise ValueError(f"A referência deve ser a versão em produção. URI encontrada: {previous_uri!r}")


def main():
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    action = sys.argv[1]
    if action == "resolve":
        print(resolve(client, os.environ["MODEL_URI"], os.environ["ENVIRONMENT"]))
        return

    name, candidate, reference = (os.environ[key] for key in ("MODEL_NAME", "CANDIDATE", "REFERENCE"))
    candidate_uri = version_uri(name, candidate)
    version_uri(name, reference)
    sha = os.environ["GITHUB_SHA"]
    if action == "pin":
        if client.get_model_version(name, candidate).status != "READY":
            raise ValueError("A versão candidata ainda não está pronta no MLflow.")
        print(candidate_uri)
    elif action == "validate":
        print(json.dumps(validation(name, candidate, reference, "/validation/flights.jsonl")))
    elif action == "staging":
        evidence = json.loads(os.environ["EVIDENCE"])
        client.set_model_version_tag(name, candidate, "promotion.staging", json.dumps(evidence))
        client.set_registered_model_alias(name, "staging", candidate)
    elif action in ("check-production", "champion"):
        check_production(client, name, candidate, reference, sha,
                         os.environ["PREVIOUS_MODEL_URI"], bool(os.environ["PREVIOUS"]))
        if action == "champion":
            client.set_registered_model_alias(name, "champion", candidate)
    else:
        raise ValueError(f"Operação desconhecida: {action}")


if __name__ == "__main__":
    main()
