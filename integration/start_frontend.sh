#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
exec "$RECIPE_ROOT/.venv/bin/python" -m uvicorn deepinfer_app:app \
    --app-dir "$RECIPE_ROOT/server-py" \
    --log-config "$RECIPE_ROOT/server-py/uvicorn_logging.json" \
    --host "${RECIPE_HOST:-127.0.0.1}" --port "${RECIPE_PORT:-18177}"
