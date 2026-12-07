# dcu_recipe

本仓库与 [DeepInfer HCU](https://github.com/wangxshuai/deepseekv41_hcu) 配套使用：recipe 负责请求协议转换、V4.1 提示词编码与图像预处理，DeepInfer 引擎负责模型推理，生成结果再由 recipe 解析为 API 响应。

p8c0 / p8c1 两节点八卡 CP8 环境使用 [Recipe 私有通道部署](integration/supernode2/README.md)，Recipe 是唯一在线入口。

BW1000 两节点 W4A8 开发环境使用 [recipe 统一服务入口](docs/bw1000-serving.zh.md)；下文的 FP8 容器步骤对应原验证环境。

## 环境和目录

以下命令针对已验证的 `deepseekv41-1112` 容器。recipe 位于 `/root/wangxian/dcu_recipe`；包含对接代码的 DeepInfer 位于 `/root/wangxian/DeepInfer-recipe-main-20261206`。模型为 `/data_add2/DeepSeek-V4.1-Flash-Channel-FP8`。

需要 Python 3.10+、仓库固定的 Rust 1.97.1、OpenCV 4.11+ 开发库及 C/C++、CMake、pkg-config、Clang/libclang。当前容器已在 `.build-deps` 安装 Rust 1.97.1 和 OpenCV 4.12.0，并建立 `.venv`；复用镜像原有 Torch、DTK 和 GPU DeepEP。不要用系统旧版 Rust/OpenCV 直接编译。

## 安装或重新编译

进入容器和仓库：

```bash
docker exec -it deepseekv41-1112 bash
cd /root/wangxian/dcu_recipe
source integration/env.sh
```

当前容器已经安装，可先检查：

```bash
python -c 'import deepseek_recipe, fastapi, httpx, uvicorn; print("recipe frontend ready")'
```

需要重新编译时，复用当前容器的依赖和 Cargo 缓存：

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

已编译的 wheel 依赖当前 `.build-deps/opencv-min/lib`，请保留该目录；不能将这个 wheel 当作独立跨机器安装包。上面的离线编译需要现有 Cargo 缓存；Python 依赖安装需要可访问的软件源或本地 wheel。

全新环境先按 [原生依赖与开发环境](docs/development.md)、[Python wheel 编译](docs/build-python-wheel.md) 安装固定工具链、OpenCV 和虚拟环境，再安装 `server-py/requirements.txt`。`.build-deps`、`.venv` 和编译产物不随 Git 仓库分发；启动脚本默认匹配当前容器路径，其他环境需调整路径。DeepInfer 的 GPU 扩展及模型运行环境也应先准备好。

## 启动 DeepInfer 引擎

先确认八张卡空闲，每卡至少 110 GiB 可用显存。以下卡号只是示例：

```bash
cd /root/wangxian/dcu_recipe
export DEEPINFER_REPO=/root/wangxian/DeepInfer-recipe-main-20261206
bash integration/start_engine.sh \
  --devices 6,7,8,9,11,12,13,15 --port 18180 \
  --max-model-len 512 --max-tokens 128
```

等待 `ONLINE_READY http://127.0.0.1:18180`。引擎使用 `DEEPINFER_REPO/examples/serve_recipe_engine.py`；该检出目录必须包含对接代码和可用的 DeepInfer 编译扩展。

## 启动 recipe 并请求

另开一个容器终端：

```bash
cd /root/wangxian/dcu_recipe
bash integration/start_frontend.sh
```

再打开一个容器终端发送请求：

```bash
curl -sS http://127.0.0.1:18177/health
curl -sS http://127.0.0.1:18177/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-flash","messages":[{"role":"user","content":"中国的首都是哪里？"}],"max_tokens":32,"temperature":0}'
```

真实入口是 `deepinfer_app:app`；原示例 `main:app` 使用 mock。前端默认监听 `127.0.0.1:18177`，引擎内部端口为 `18180`。也支持 `/v1/responses`、`/v1/messages`，模型别名为 `deepseek-flash`、`DeepSeek-V4.1-Flash`、`deepseek-v41`。

图片采用 Chat Completions `image_url` 格式，容器无法访问外网图片时使用 base64 data URL。完整图片请求、构建和排障说明见 [DeepInfer 对接指南](docs/deepinfer-integration.zh.md)。

可通过 `DEEPINFER_REPO` 指定引擎仓库，`DEEPINFER_RECIPE_BACKEND` 指定后端 URL，`RECIPE_PORT` 指定前端端口；更改引擎端口时同步修改前端的后端 URL。

## 关闭及验证范围

```bash
curl -sS -X POST http://127.0.0.1:18180/shutdown
```

等待模型进程退出和显存归还，前端终端按 Ctrl+C。

2026-12-06 在上述环境通过 87 项单元测试，以及最终一轮 7 次真实生成和 7 项错误输入检查；文本、多轮、三种协议、缓冲 SSE、图片推理均通过，图片回答“胡萝卜。”。本次按 EP8/DP8/CP1 串行运行，默认上下文512、输出上限128；长上下文和并发不在本轮验证范围。SSE 在模型完整生成后发送，非逐 token 引擎流式；约束解码和协议 logprobs 暂不支持。recipe 解析工具标记但不执行工具。
