"""Escolha, validação e promoção de versões do projeto no Model Registry."""
import json
import math
import os
import re
import sys

REGISTRY = "flight-delay"
PROMOTION_METRICS = ("f1_macro", "recall_severe_delay")
ALIAS = {"staging": "staging", "production": "champion"}


def split_uri(uri):
    match = re.fullmatch(r"models:/([A-Za-z0-9_.-]+)/([1-9][0-9]*)", uri)
    if not match:
        raise ValueError(f"Indica uma versão numérica, por exemplo models:/flight-delay/2. Recebi {uri!r}.")
    return match.groups()


def registered(client):
    from mlflow.exceptions import MlflowException

    try:
        return client.get_registered_model(REGISTRY)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        return None


def resolve(client, fallback_uri, environment):
    """Nos deploys de código, preferir a versão aprovada; na migração aceitar o URI configurado."""
    model = registered(client)
    alias = ALIAS[environment]
    if model and alias in model.aliases:
        return f"models:/{REGISTRY}/{model.aliases[alias]}"
    if not fallback_uri:
        if environment == "staging":
            return ""  # staging de código sem modelo; uma promoção sempre exige URI numérico
        raise ValueError("Define MODEL_URI como baseline ou promove um primeiro champion.")
    if "@" in fallback_uri:
        match = re.fullmatch(r"models:/([A-Za-z0-9_.-]+)@([A-Za-z0-9_.-]+)", fallback_uri)
        if not match:
            raise ValueError("Alias MLflow inválido.")
        name, tag = match.groups()
        version = client.get_model_version_by_alias(name, tag).version
        return f"models:/{name}/{version}"
    split_uri(fallback_uri)
    return fallback_uri


def candidate_uri(client, uri):
    """Adotar um registo anterior pelo seu artefacto original, preservando a ligação ao treino."""
    from mlflow.exceptions import MlflowException

    name, number = split_uri(uri)
    source = client.get_model_version(name, number)
    if source.status != "READY":
        raise ValueError(f"Modelo indisponível: {uri} ({source.status}).")
    if name == REGISTRY:
        return uri
    if not registered(client):
        try:
            client.create_registered_model(REGISTRY)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
    token = None
    while True:
        page = client.search_model_versions(f"name = '{REGISTRY}'", page_token=token)
        for version in page:
            if version.tags.get("promotion.origin") == uri and version.status == "READY":
                return f"models:/{REGISTRY}/{version.version}"
        token = page.token
        if not token:
            break

    version = client.create_model_version(
        name=REGISTRY, source=source.source, run_id=source.run_id,
        tags={"promotion.origin": uri}, model_id=source.model_id,
    )
    if version.status != "READY":
        raise ValueError(f"A versão importada ficou no estado {version.status}.")
    return f"models:/{REGISTRY}/{version.version}"


def run_results(client, uri):
    """Ler as métricas da execução associada a esta versão numérica."""
    version = client.get_model_version(*split_uri(uri))
    if version.status != "READY" or not version.run_id:
        raise ValueError(f"{uri} precisa de uma versão READY com uma run associada.")
    run = client.get_run(version.run_id)
    if run.info.status != "FINISHED":
        raise ValueError(f"A run {version.run_id} de {uri} está em {run.info.status}.")

    metrics = {}
    for key in PROMOTION_METRICS:
        value = run.data.metrics.get(key)
        if value is None or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Métrica {key} ausente ou inválida na run {version.run_id} de {uri}.")
        metrics[key] = value
    return {
        "run_id": version.run_id,
        "metrics": metrics,
        "dataset_version": run.data.params.get("dataset_version"),
        "test_rows": run.data.params.get("test_rows"),
    }


def compare_metrics(client, candidate, reference):
    results = {uri: run_results(client, uri) for uri in dict.fromkeys((candidate, reference))}
    new = results[candidate]
    baseline = results[reference]
    if any(new[key] != baseline[key] for key in ("dataset_version", "test_rows")):
        print("::warning::Os datasets ou as contagens de teste diferem. Confirma se as avaliações são comparáveis.",
              file=sys.stderr)

    for key in PROMOTION_METRICS:
        current = new["metrics"][key]
        previous = baseline["metrics"][key]
        if current < previous:
            raise ValueError(f"A candidata regrediu em {key}: {current} < {previous}.")
    return {
        "candidate": candidate,
        "reference": reference,
        "sha": os.environ["GITHUB_SHA"],
        "image_id": os.environ["IMAGE_ID"],
        "runs": results,
    }


def check_production(client, candidate, reference, sha, image_id, previous_uri, has_previous):
    name, version = split_uri(candidate)
    if name != REGISTRY:
        raise ValueError("A VM2 deve receber a versão de flight-delay validada na VM3.")
    aliases = client.get_registered_model(name).aliases
    if str(aliases.get("staging", "")) != version:
        raise ValueError("O alias staging deixou de apontar para esta candidata.")
    evidence = json.loads(client.get_model_version(name, version).tags.get("promotion.staging", "{}"))
    expected = {"candidate": candidate, "reference": reference, "sha": sha, "image_id": image_id}
    if any(evidence.get(key) != value for key, value in expected.items()):
        raise ValueError("A evidência de staging não corresponde a este modelo, referência e imagem.")
    champion = aliases.get("champion")
    if champion is not None and f"models:/{REGISTRY}/{champion}" != reference:
        raise ValueError(f"O champion mudou para {champion}. Repete a comparação.")
    if has_previous and previous_uri != reference:
        raise ValueError(f"A referência deve ser a versão que está em produção ({previous_uri!r}).")


def main():
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    action = sys.argv[1]
    if action == "resolve":
        print(resolve(client, os.environ.get("MODEL_URI", ""), os.environ["ENVIRONMENT"]))
        return
    reference = os.environ["REFERENCE"]
    split_uri(reference)
    if action == "prepare":
        print(candidate_uri(client, os.environ["CANDIDATE"]))
        return
    candidate = os.environ["MODEL_URI"]
    name, version = split_uri(candidate)
    if name != REGISTRY:
        raise ValueError("O modelo para promoção deve pertencer ao registo flight-delay.")
    if action == "compare":
        print(json.dumps(compare_metrics(client, candidate, reference), allow_nan=False))
    elif action == "staging":
        client.set_model_version_tag(name, version, "promotion.staging", os.environ["EVIDENCE"])
        client.set_registered_model_alias(name, "staging", version)
    elif action in ("check-production", "champion"):
        check_production(client, candidate, reference, os.environ["GITHUB_SHA"], os.environ["IMAGE_ID"],
                         os.environ["PREVIOUS_MODEL_URI"], bool(os.environ["PREVIOUS"]))
        if action == "champion":
            client.set_registered_model_alias(name, "champion", version)
    else:
        raise ValueError(f"Operação desconhecida: {action}")


if __name__ == "__main__":
    main()
