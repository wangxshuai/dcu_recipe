# dcu_recipe

**English** | [中文](README.zh.md)

Use this repository with [DeepInfer HCU](https://github.com/wangxshuai/deepseekv41_hcu). Recipe converts API requests, encodes V4.1 conversations and prepares images; DeepInfer runs the model; recipe parses the generated output into API responses.

## Environment

The commands below target the validated `deepseekv41-1112` container:

- Recipe: `/root/wangxian/dcu_recipe`.
- DeepInfer with the adapter: `/root/wangxian/DeepInfer-recipe-main-20261206`.
- Checkpoint: `/data_add2/DeepSeek-V4.1-Flash-Channel-FP8`.
- Python 3.10+, pinned Rust 1.97.1, OpenCV 4.11+ headers/libraries, a C/C++ compiler, CMake, pkg-config and Clang/libclang.

This container already has an isolated `.venv`, Rust 1.97.1 and OpenCV 4.12.0 under `.build-deps`. It reuses the existing Torch, DTK and GPU DeepEP installation.

## Install or rebuild

```bash
docker exec -it deepseekv41-1112 bash
cd /root/wangxian/dcu_recipe
source integration/env.sh
python -c 'import deepseek_recipe, fastapi, httpx, uvicorn; print("recipe frontend ready")'
```

To rebuild using this container's installed dependencies and Cargo cache:

```bash
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export RUSTFLAGS="-L$PWD/.build-deps/opencv-min/lib -C link-arg=-Wl,-rpath,$PWD/.build-deps/opencv-min/lib"
CARGO_NET_OFFLINE=true maturin build --release --locked \
  --manifest-path deepseek-recipe-python/Cargo.toml \
  -i .venv/bin/python --out .build-deps/wheels --auditwheel skip
python -m pip install --no-deps --force-reinstall \
  .build-deps/wheels/deepseek_recipe-0.2.0-cp310-abi3-linux_x86_64.whl
python -m pip install -r server-py/requirements.txt
```

Keep `.build-deps/opencv-min/lib`: this wheel references its native libraries and is not a standalone portable wheel. Offline rebuilding requires the existing Cargo cache; installing Python dependencies requires a reachable package index or local wheels.

For a fresh environment, follow the [development guide](docs/development.md) and [wheel build guide](docs/build-python-wheel.md) to install the pinned toolchain, OpenCV and a virtual environment, then install `server-py/requirements.txt`. Git does not distribute `.build-deps`, `.venv`, the checkpoint or the DeepInfer extension. The launch scripts default to this container's paths; adjust them for other environments and prepare the DeepInfer GPU runtime first.

## Start the engine

Choose eight idle devices with at least 110 GiB free per device; the IDs below are examples:

```bash
cd /root/wangxian/dcu_recipe
export DEEPINFER_REPO=/root/wangxian/DeepInfer-recipe-main-20261206
bash integration/start_engine.sh \
  --devices 6,7,8,9,11,12,13,15 --port 18180 \
  --max-model-len 512 --max-tokens 128
```

Wait for `ONLINE_READY http://127.0.0.1:18180`. The selected DeepInfer checkout must contain `examples/serve_recipe_engine.py` and a working compiled extension.

## Start recipe and send a request

In another container terminal:

```bash
cd /root/wangxian/dcu_recipe
bash integration/start_frontend.sh
```

From a third container terminal:

```bash
curl -sS http://127.0.0.1:18177/health
curl -sS http://127.0.0.1:18177/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-flash","messages":[{"role":"user","content":"What is the capital of China?"}],"max_tokens":32,"temperature":0}'
```

Use `deepinfer_app:app` for real inference; the original `main:app` is a mock example. Both services bind to loopback. `/v1/responses` and `/v1/messages` are also supported. Accepted model aliases: `deepseek-flash`, `DeepSeek-V4.1-Flash`, `deepseek-v41`.

Images use Chat Completions `image_url`; use a base64 data URL when external image URLs are unreachable. See the [integration guide](docs/deepinfer-integration.zh.md) for a complete image request and troubleshooting.

Set `DEEPINFER_REPO` to change the engine checkout, `DEEPINFER_RECIPE_BACKEND` for its URL and `RECIPE_PORT` for the frontend port. Changing the engine port also requires updating the backend URL used by the frontend.

## Stop and scope

```bash
curl -sS -X POST http://127.0.0.1:18180/shutdown
```

Wait for engine exit and GPU memory release; stop the frontend with Ctrl+C.

Validated on 2026-12-06: 87 unit tests, plus a final round of seven real generations and seven invalid-input checks. Text, conversation history, three API protocols, buffered SSE and image inference passed. The current adapter is serial EP8/DP8/CP1, with a default 512-token context and 128-token output cap. SSE is sent after complete generation, rather than incremental engine token streaming. Long-context/concurrent serving was not validated here; constrained decoding and API logprobs are unavailable. Recipe parses tool markers but does not execute tools.
