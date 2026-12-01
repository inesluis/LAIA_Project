#!/usr/bin/env bash
# Usa a imagem da API para executar o cliente MLflow com as dependências do projeto.
set -euo pipefail
mounts=()
if [[ $1 == validate ]]; then
    : "${PROMOTION_VALIDATION_FILE:?Define o caminho absoluto do JSONL de validação na VM3.}"
    test -f "$PROMOTION_VALIDATION_FILE"
    mounts+=(--mount "type=bind,src=$PROMOTION_VALIDATION_FILE,dst=/validation/flights.jsonl,readonly")
fi
docker run --rm -i "${mounts[@]}" \
    -e MLFLOW_TRACKING_URI -e MODEL_URI -e ENVIRONMENT -e MODEL_NAME -e CANDIDATE -e REFERENCE \
    -e GITHUB_SHA -e PREVIOUS -e PREVIOUS_MODEL_URI -e EVIDENCE \
    "$IMAGE:$GITHUB_SHA" python - "$1" < scripts/promote_model.py
