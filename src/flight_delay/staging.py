"""Selecionar a versão de staging antes do deploy e só a confirmar depois dos testes."""

import os
import re
import sys


def scores(client, version):
    """Devolve a base de comparação e as duas métricas, ou None para uma run inválida."""
    if version.status != "READY" or not version.run_id:
        return None
    run = client.get_run(version.run_id)
    if run.info.status != "FINISHED" or run.info.lifecycle_stage != "active":
        return None
    params = run.data.params
    dataset = params.get("dataset_version"), params.get("test_rows")
    metrics = run.data.metrics
    values = metrics.get("f1_macro"), metrics.get("recall_severe_delay")
    if not all(dataset) or any(value is None or not 0 <= value <= 1 for value in values):
        return None
    return dataset, values


def versions(client, name):
    token = None
    while True:
        page = client.search_model_versions(f"name = '{name}'", page_token=token)
        yield from page
        token = page.token
        if not token:
            return


def select(client, uri):
    # Os treinos da equipa usam nomes diferentes para pipelines com entradas diferentes.
    match = re.fullmatch(r"models:/([A-Za-z0-9_.-]+)(?:/([1-9]\d*)|@staging)", uri)
    if not match:
        raise ValueError("Em staging, indica models:/<nome>/<versão> ou models:/<nome>@staging.")
    name, initial = match.groups()
    current = client.get_registered_model(name).aliases.get("staging") or initial
    if not current:
        raise ValueError("Ainda não há alias staging. Define um MODEL_URI numérico inicial.")
    baseline = scores(client, client.get_model_version(name, current))
    if not baseline:
        raise ValueError(f"Referência {name}/{current} sem run, métricas ou parâmetros válidos.")
    dataset, reference = baseline
    # Comparar sempre com a referência inicial, independentemente da ordem do MLflow.
    best = reference
    selected = current
    for version in sorted(versions(client, name), key=lambda v: int(v.version)):
        if int(version.version) <= int(current):
            continue
        result = scores(client, version)
        if not result or result[0] != dataset:
            continue
        f1, recall = result[1]
        if f1 < reference[0] or recall < reference[1]:
            continue
        # Prioridade ao F1, depois ao recall. Um empate total preserva a versão anterior.
        if (f1, recall) > best:
            selected, best = version.version, (f1, recall)

    print(f"{name}/{current} → {name}/{selected} | F1 macro {reference[0]} → {best[0]} | "
          f"recall severe_delay {reference[1]} → {best[1]}", file=sys.stderr)
    return f"models:/{name}/{selected}"


def confirm(client, uri):
    match = re.fullmatch(r"models:/([A-Za-z0-9_.-]+)/([1-9]\d*)", uri)
    if not match:
        raise ValueError("Só se pode confirmar a versão numérica que a API testou.")
    name, number = match.groups()
    client.set_registered_model_alias(name, "staging", number)


if __name__ == "__main__":
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    uri = os.environ["MODEL_URI"]
    if sys.argv[1] == "select":
        print(select(client, uri))
    elif sys.argv[1] == "confirm":
        confirm(client, uri)
    else:
        raise SystemExit("Usa select ou confirm.")
