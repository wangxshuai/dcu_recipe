#!/bin/bash
set -eo pipefail
RECIPE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
: "${DEEPINFER_REPO:?Set DEEPINFER_REPO to the paired DeepInfer checkout}"
: "${ENGINE_SESSION:?Use the same new shared directory on both nodes}"
: "${NODE_RANK:?Set NODE_RANK to 0 or 1}"
source "$DEEPINFER_REPO/deployment/dtk-fp8/supernode_2/recipe/activate_engine.sh"
export MASTER_ADDR="${MASTER_ADDR:-172.20.2.81}" MASTER_PORT="${MASTER_PORT:-29571}"
cd "$DEEPINFER_REPO"
# Use the container's GPU Python. Recipe's native wheel runs in the frontend.
exec "${ENGINE_PYTHON:-/usr/bin/python}" -u "$RECIPE_ROOT/server-py/engine_worker.py" \
  --engine-repo "$DEEPINFER_REPO" --node-rank "$NODE_RANK" --session-dir "$ENGINE_SESSION" \
  --model "${MODEL_PATH:-/public/ai_data/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8}" \
  --socket "${DEEPINFER_RECIPE_UDS:-/tmp/wangxian-recipe-supernode2/engine.sock}" \
  --devices "${ENGINE_DEVICES:-0,1,2,3}" --max-model-len "${ENGINE_CONTEXT:-262176}" \
  --max-tokens "${ENGINE_MAX_TOKENS:-4096}" --chunk-tokens "${ENGINE_CHUNK_TOKENS:-64000}" "$@"
