#!/bin/bash
set -euo pipefail
: "${DEEPINFER_REPO:?Set DEEPINFER_REPO to the paired DeepInfer checkout}"
exec bash "$DEEPINFER_REPO/deployment/dtk-fp8/supernode_2/recipe/start_engine.sh" "$@"
