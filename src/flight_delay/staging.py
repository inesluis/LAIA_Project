"""Ordena as variantes registadas e confirma staging só depois dos testes HTTP."""

import asyncio
import os
import re
import sys

NAMES = tuple(f"xgboost_v{i}" for i in range(1, 8))
URI = re.compile(r"models:/(xgboost_v[1-7])/([1-9][0-9]*)")
FILES = {"dataset_completo.v1.parquet", "dataset_completo.v2.parquet"}


def scores(client, version):
    if version.status != "READY" or not version.run_id:
        return None
    run = client.get_run(version.run_id)
    if run.info.status != "FINISHED" or run.info.lifecycle_stage != "active":
        return None
    p, m = run.data.params, run.data.metrics
    dataset = p.get("dataset_version"), p.get("test_rows")
    values = m.get("f1_macro"), m.get("recall_severe_delay")
    if not all(dataset) or any(x is None or not 0 <= x <= 1 for x in values):
        return None
    return dataset, values


def class_counts(run_id):
    """Totais reais por classe, independentemente das previsões."""
    from mlflow.artifacts import load_dict

    matrix = load_dict(f"runs:/{run_id}/confusion_matrix.json")["confusion_matrix"]
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("Esperava uma matriz de confusão 3x3.")
    return tuple(sum(row) for row in matrix)


def comparable(ref, other, version, candidate, counts):
    if ref == other:
        return True
    # Os dois Parquets do projeto podem diferir nos atributos. Comparar os
    # totais de teste por classe é uma salvaguarda, não uma prova de identidade.
    if ref[1] != other[1] or {ref[0], other[0]} != FILES:
        return False
    try:
        for run_id in (version.run_id, candidate.run_id):
            if run_id not in counts:
                counts[run_id] = class_counts(run_id)
        totals = counts[version.run_id]
        return totals == counts[candidate.run_id] and sum(totals) == int(ref[1])
    except Exception as error:
        print(f"Não foi possível comparar as avaliações: {error}", file=sys.stderr)
        return False


def registry(client):
    """Cada nome tem a sua própria numeração. Não comparar números entre variantes."""
    versions, aliases = {}, []
    for name in NAMES:
        token = None
        while True:
            page = client.search_model_versions(f"name = '{name}'", page_token=token)
            if page and not token:
                number = client.get_registered_model(name).aliases.get("staging")
                if number:
                    aliases.append(f"models:/{name}/{number}")
            for version in page:
                uri = f"models:/{name}/{version.version}"
                versions[uri] = version
            token = page.token
            if not token:
                break
    return versions, aliases


def rank(client, initial, live=""):
    versions, aliases = registry(client)
    if len(aliases) > 1:
        raise ValueError(f"Há vários aliases staging. Confirma a versão da VM3: {aliases}")
    current = live or (aliases[0] if aliases else initial)
    if live and aliases and live != aliases[0]:
        raise ValueError("O alias staging difere do modelo servido na VM3. Verifica /metrics.")
    if current not in versions:
        raise ValueError("Define MODEL_URI com uma referência numérica existente, por exemplo models:/xgboost_v1/1.")
    baseline = scores(client, versions[current])
    if not baseline:
        raise ValueError(f"Referência inválida: {current}")
    dataset, reference = baseline
    best = []
    counts = {}
    for uri, version in versions.items():
        if uri == current:
            continue
        result = scores(client, version)
        if not result:
            continue
        other, metrics = result
        if metrics == reference or any(a < b for a, b in zip(metrics, reference)):
            continue
        if comparable(dataset, other, versions[current], version, counts):
            best.append((metrics, uri))
    # Em empate, nome e versão numérica garantem ordem estável entre páginas.
    best.sort(key=lambda item: (-item[0][0], -item[0][1], item[1].rsplit("/", 1)[0],
                                int(item[1].rsplit("/", 1)[1])))
    for metrics, uri in best:
        print(f"{uri}: F1 e recall {metrics} vs {current} {reference}", file=sys.stderr)
    return [uri for _, uri in best] + [current]


async def probe():
    """Usar as funções reais da API numa instância descartável, sem expor portas."""
    from flight_delay.serving.app import app, classify, lifespan
    from flight_delay.serving.schemas import ClassifyRequest, ClassifyResponse

    request = ClassifyRequest(instances=[
        dict(FL_DATE="2025-05-15", OP_UNIQUE_CARRIER="AA", ORIGIN="JFK", DEST="LAX",
             CRS_DEP_TIME=830, CRS_ARR_TIME=1145, CRS_ELAPSED_TIME=375, DISTANCE=2475),
        dict(FL_DATE="2025-05-16", OP_UNIQUE_CARRIER="DL", ORIGIN="ATL", DEST="ORD",
             CRS_DEP_TIME=1400, CRS_ARR_TIME=1530, CRS_ELAPSED_TIME=150, DISTANCE=606),
    ])
    async with lifespan(app):
        response = ClassifyResponse.model_validate(classify(request))
        if len(response.classifications) != len(request.instances):
            raise ValueError("Número de previsões inválido.")


def confirm(client, uri):
    match = URI.fullmatch(uri)
    if not match:
        raise ValueError("Só é possível confirmar um URI numérico da equipa.")
    name, number = match.groups()
    _, aliases = registry(client)
    client.set_registered_model_alias(name, "staging", number)
    for old in aliases:
        old_name = old.split("/")[1]
        if old_name != name:
            client.delete_registered_model_alias(old_name, "staging")


if __name__ == "__main__":
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    uri = os.environ["MODEL_URI"]
    if sys.argv[1] == "rank":
        print(*rank(client, uri, os.getenv("PREVIOUS_MODEL_URI")), sep="\n")
    elif sys.argv[1] == "probe" and URI.fullmatch(uri):
        asyncio.run(probe())
    elif sys.argv[1] == "confirm":
        confirm(client, uri)
    else:
        raise SystemExit("Usa rank, probe ou confirm.")
