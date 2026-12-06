#!/bin/bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export PYTHONPATH="${PYTHONPATH:-}"
source /root/wangxian/activate_direct_fp8.sh
export TRITON_HIP_CLANG_PATH=/opt/dtk/aillvm/bin/clang-18
export PYTHONPATH="$DEEPINFER_REPO/deployment/dtk-fp8/compat-python:$DEEPINFER_REPO/examples:$DEEPINFER_REPO:${PYTHONPATH:-}"
export DEEPINFER_DTK_EP_BACKEND=legacy
export DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL=0
export NCCL_P2P_DISABLE=0 NCCL_SHM_DISABLE=0
unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES
cd "$DEEPINFER_REPO"
exec "$RECIPE_ROOT/.venv/bin/python" -u examples/serve_recipe_engine.py "$@"
