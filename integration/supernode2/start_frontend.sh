#!/bin/bash
set -euo pipefail
RECIPE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export DEEPINFER_RECIPE_UDS="${DEEPINFER_RECIPE_UDS:-/tmp/wangxian-recipe-supernode2/engine.sock}"
export DEEPINFER_RECIPE_TOKENIZER="${DEEPINFER_RECIPE_TOKENIZER:-${MODEL_PATH:-/public/ai_data/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8}/tokenizer.json}"
export DEEPINFER_RECIPE_TIMEOUT="${DEEPINFER_RECIPE_TIMEOUT:-21600}"
export PYTHONPATH="$RECIPE_ROOT/server-py${PYTHONPATH:+:$PYTHONPATH}"
exec "$RECIPE_ROOT/.venv/bin/python" -m uvicorn deepinfer_app:app \
  --app-dir "$RECIPE_ROOT/server-py" --workers 1 --host "${RECIPE_HOST:-127.0.0.1}" --port "${RECIPE_PORT:-18080}"
