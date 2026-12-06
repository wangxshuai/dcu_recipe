#!/bin/bash
RECIPE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export RECIPE_ROOT
export DEEPINFER_REPO="${DEEPINFER_REPO:-/root/wangxian/DeepInfer-recipe-main-20261206}"
export DEEPINFER_RECIPE_BACKEND="${DEEPINFER_RECIPE_BACKEND:-http://127.0.0.1:18180}"
export PATH="$RECIPE_ROOT/.venv/bin:$RECIPE_ROOT/.build-deps/rust-1.97.1/bin:$PATH"
export CARGO_HOME="$RECIPE_ROOT/.build-deps/cargo-home"
export PKG_CONFIG_PATH="$RECIPE_ROOT/.build-deps/opencv-min/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export LIBCLANG_PATH=/opt/dtk/aillvm/lib
export CLANG_PATH=/opt/dtk/aillvm/bin/clang
export PYTHONPATH="$RECIPE_ROOT/server-py${PYTHONPATH:+:$PYTHONPATH}"
