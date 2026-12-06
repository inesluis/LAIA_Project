#!/usr/bin/env bash
# Usa a imagem da API para executar o cliente MLflow com as dependências do projeto.
set -euo pipefail
docker run --rm -i \
    -e MLFLOW_TRACKING_URI -e MODEL_URI -e ENVIRONMENT -e IMAGE_ID -e CANDIDATE -e REFERENCE \
    -e GITHUB_SHA -e PREVIOUS -e PREVIOUS_MODEL_URI -e EVIDENCE \
    "${IMAGE_ID:-$IMAGE:$GITHUB_SHA}" python - "$1" < scripts/promote_model.py
