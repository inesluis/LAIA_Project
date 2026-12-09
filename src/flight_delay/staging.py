"""Ordena as variantes registadas e confirma staging só depois dos testes HTTP."""

import asyncio
import os
import re
import sys
from math import fsum

# O workflow troca um URI numérico por linha. Não aceitar aliases nem separadores de URI no nome.
URI = re.compile(r'models:/([^/@?#%"\\\x00-\x1f\x7f]+)/([1-9][0-9]*)')
METRICS = ("f1_macro", "recall_severe_delay", "precision_ontime")


def scores(client, version):
    """Lê só metadados e métricas. A compatibilidade é verificada no probe."""
    if version.status != "READY" or not version.run_id:
        return None
    try:
        run = client.get_run(version.run_id)
    except Exception as error:
        # Uma run apagada não deve impedir a seleção. Propagar erros de rede ou acesso.
        if getattr(error, "error_code", None) != "RESOURCE_DOES_NOT_EXIST":
            raise
        return None
    if run.info.status != "FINISHED" or run.info.lifecycle_stage != "active":
        return None
    metrics = run.data.metrics
    values = tuple(metrics.get(key) for key in METRICS)
    if any(x is None or not 0 <= x <= 1 for x in values):
        return None
    return values


def registry(client):
    """Cada nome tem a sua própria numeração. Não comparar números entre variantes."""
    versions, aliases = {}, []
    token = None
    while True:
        # Sem filtro de nome, cada página pode conter versões de vários modelos.
        page = client.search_model_versions(page_token=token)
        for version in page:
            uri = f"models:/{version.name}/{version.version}"
            if not URI.fullmatch(uri):
                print(f"URI de modelo ignorado: {uri!r}", file=sys.stderr)
                continue
            versions[uri] = version
        token = page.token
        if not token:
            break

    for name in sorted({v.name for v in versions.values()}):
        number = client.get_registered_model(name).aliases.get("staging")
        if number:
            aliases.append(f"models:/{name}/{number}")
    return versions, aliases


def rank(client, initial, live=""):
    versions, aliases = registry(client)
    if len(aliases) > 1:
        raise ValueError(f"Há vários aliases staging. Confirma a versão da VM3: {aliases}")
    current = live or (aliases[0] if aliases else initial)
    if live and aliases and live != aliases[0]:
        raise ValueError("O alias staging difere do modelo servido na VM3. Verifica /metrics.")
    ranked = []
    for uri, version in versions.items():
        values = scores(client, version)
        if values is None:
            print(f"{uri}: versão, run ou métricas inválidas ou em falta.", file=sys.stderr)
            continue
        f1, recall, precision = values
        score = fsum((0.50 * precision, 0.25 * f1, 0.25 * recall))
        print(f"{uri}: {dict(zip(METRICS, values))} pontuação={score}", file=sys.stderr)
        ranked.append((score, uri))

    if not ranked:
        raise ValueError(f"Nenhuma versão elegível com as três métricas: {METRICS}.")

    # Em empate preferir o atual. Manter as restantes como alternativas para o probe.
    ranked.sort(key=lambda item: (-item[0], item[1] != current, item[1]))
    return [uri for _, uri in ranked]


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
    versions, aliases = registry(client)
    if uri not in versions or len(aliases) > 1:
        raise ValueError("Confirma a versão e os aliases de staging no MLflow.")
    client.set_registered_model_alias(name, "staging", number)
    for old in aliases:
        old_name = old.split("/")[1]
        if old_name != name:
            client.delete_registered_model_alias(old_name, "staging")


if __name__ == "__main__":
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    uri = os.getenv("MODEL_URI", "")
    if sys.argv[1] == "rank":
        print(*rank(client, uri, os.getenv("PREVIOUS_MODEL_URI")), sep="\n")
    elif sys.argv[1] == "probe" and URI.fullmatch(uri):
        asyncio.run(probe())
    elif sys.argv[1] == "confirm":
        confirm(client, uri)
    else:
        raise SystemExit("Usa rank, probe ou confirm.")
