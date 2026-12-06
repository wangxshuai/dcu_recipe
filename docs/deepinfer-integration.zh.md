# dcu_recipe + DeepInfer HCU

本对接使用 dcu_recipe 的 Rust Python 原生扩展完成协议转换、V4.1 提示词编码、图像解析与输出解析；独立 DeepInfer 进程负责模型计算。HTTP 前端采用 `server-py/deepinfer_app.py`，只接受当前引擎对应的 V4.1 模型名称。

## 当前容器和目录

- 容器：`deepseekv41-1112`。
- recipe：`/root/wangxian/dcu_recipe`，原始提交 `36b2d00`。
- DeepInfer：`/root/wangxian/DeepInfer-recipe-main-20261206`，基于 main `a19612b`。
- Rust 1.97.1、OpenCV 4.12.0 和 Cargo 下载缓存在 recipe 的 `.build-deps`；Python 环境为 `.venv`，不替换镜像全局 Torch 或 OpenCV。
- wheel：`.build-deps/wheels/deepseek_recipe-0.2.0-cp310-abi3-linux_x86_64.whl`。

## 启动

先选择八张空闲卡，等待其他任务退出、显存归还。卡号仅为示例，不能照抄占用中的卡。第一个终端：

```bash
docker exec -it deepseekv41-1112 bash
cd /root/wangxian/dcu_recipe
bash integration/start_engine.sh \
  --devices 6,7,8,9,11,12,13,15 --port 18180 \
  --max-model-len 512 --max-tokens 128
```

等待 `ONLINE_READY http://127.0.0.1:18180`。第二个容器终端：

```bash
cd /root/wangxian/dcu_recipe
bash integration/start_frontend.sh
```

对接入口为 `deepinfer_app:app`。原示例 `main:app` 仍是 mock 示例。前端默认绑定 `127.0.0.1:18177`；引擎绑定 `127.0.0.1:18180`。可用 `RECIPE_PORT`、`DEEPINFER_RECIPE_BACKEND`、`DEEPINFER_REPO` 改变前端端口、后端 URL 和引擎检出目录。

## 请求

```bash
curl -sS http://127.0.0.1:18177/health
curl -sS http://127.0.0.1:18177/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-flash","messages":[{"role":"user","content":"中国的首都是哪里？"}],"max_tokens":32,"temperature":0}'
```

也提供 `/v1/responses`、`/v1/messages`。支持名称 `deepseek-flash`、`DeepSeek-V4.1-Flash`、`deepseek-v41`，默认非思考模式。图片沿用 Chat Completions 的 `image_url` 格式；容器外网受限时使用 `data:image/...;base64,...` 数据 URL。

图片请求示例（在已启动前后端后执行，读取现有示例图片）：

```bash
cd /root/wangxian/dcu_recipe
source integration/env.sh
python - <<'PY'
import base64, io, json, os, urllib.request
from pathlib import Path
from PIL import Image
image = Image.open(Path(os.environ["DEEPINFER_REPO"]) / "examples/images/carrots.jpeg").convert("RGB")
image.thumbnail((112, 112))
buffer = io.BytesIO()
image.save(buffer, format="JPEG")
url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
body = {"model": "deepseek-flash", "temperature": 0, "max_tokens": 32,
        "messages": [{"role": "system", "content": "请根据图片直接回答问题，用一句简短中文作答。"},
                     {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                 {"type": "text", "text": "图中是什么蔬菜？"}]}]}
request = urllib.request.Request("http://127.0.0.1:18177/v1/chat/completions",
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
print(urllib.request.urlopen(request, timeout=600).read().decode())
PY
```

当前是单节点 EP8/DP8/CP1 的串行适配，每 rank 执行同一请求；SSE 在模型完整生成后传输解析结果，不是逐 token 引擎流式或在线并发吞吐服务。默认上下文512、输出上限128，可以通过引擎启动参数调整（上下文256–4096）。未指定输出上限时，按实际剩余上下文及引擎上限限制；显式超过上限会报错。约束解码及协议 logprobs 暂不提供，明确拒绝。Rust 负责协议层 stop/工具标记解析，不执行工具。

通过 recipe 的 `DeepseekV41Encoding.encode(conversation)` 生成 token IDs，恰有一个 BOS；引擎不再添加聊天模板或 BOS。词表校验采用模型实际输入词表，包含合法新增控制 token。图像占位符映射到引擎配置的 ID，图像真实展开长度在引擎内再次估算并检查，超出上下文时拒绝，不能截断后继续。

引擎返回 raw text，适配器只移除已被实际 EOS token 终止的句末结束标记，保留推理和工具标记供 recipe 的 StreamProcessor 解析；不能提前用 `skip_special_tokens=True` 删除全部控制标记。

## 关闭

```bash
curl -sS -X POST http://127.0.0.1:18180/shutdown
```

确认引擎退出并归还显存；前端终端按 Ctrl+C。日志和验证结果位于 `integration-logs/` 以及 `/root/wangxian/logs/recipe-integration-20261206/`。

## 重新编译已有环境

```bash
cd /root/wangxian/dcu_recipe
source integration/env.sh
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export RUSTFLAGS="-L$PWD/.build-deps/opencv-min/lib -C link-arg=-Wl,-rpath,$PWD/.build-deps/opencv-min/lib"
CARGO_NET_OFFLINE=true maturin build --release --locked \
  --manifest-path deepseek-recipe-python/Cargo.toml -i .venv/bin/python \
  --out .build-deps/wheels --auditwheel skip
.venv/bin/python -m pip install --no-deps --force-reinstall .build-deps/wheels/*.whl
```

以上命令复用已安装的本机依赖与 Cargo 缓存。wheel 带当前 OpenCV 路径的 rpath，依赖 `.build-deps/opencv-min/lib`；若单独分发 wheel，需要另行打包其原生动态库。全新机器依赖安装见原开发文档。

## 本次验证（2026-12-06）

- recipe 原生扩展在该容器编译、安装并实际导入成功；Rust 1.97.1、OpenCV 4.12.0、Python 3.10。
- 65 项 recipe/Python/前端测试及 22 项引擎请求契约测试通过。前端单元测试的 HTTP 引擎使用 mock；以下端到端测试使用真实权重和八卡引擎。
- 最终一轮 7 次真实生成通过：普通文本、多轮对话、Responses、Messages、缓冲 SSE、图片及错误请求后的正常生成。北京/伦敦问题回答正确，图片回答“胡萝卜。”，正文无句末 EOS 标记。
- 每个真实请求的八 rank 输出 token 完全一致、logprobs 有限；图片请求八 rank 均观察到视觉网络调用。
- 7 项无效请求（错误模型、输出超限、未支持约束、重复 BOS、越界 token、图片缺失、上下文超限）均返回400，后续正常请求仍可完成。
- 本次验证上下文512、输出请求32，实际输出3–8 token；不代表已验证所有模型能力、长上下文或并发。验证服务已正常关闭，八卡显存归还，未停止其他任务。
- 原始结果在 recipe 的 `integration-logs/real-requests-v4.json`、`image-and-validation-v2.json`，八 rank 记录在 `/root/wangxian/logs/recipe-integration-20261206/rank-consistency.json`。
