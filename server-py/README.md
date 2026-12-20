# server-py：DeepInfer HTTP 前端

真实推理入口是 [`deepinfer_app.py`](deepinfer_app.py) 中的 `app`，启动模块为
`deepinfer_app:app`。它复用 [`main.py`](main.py) 的协议转换、请求准备和响应处理，
通过 HTTP 调用独立的 DeepInfer 引擎。直接启动 `main:app` 则使用原 mock 推理。

## 安装和路径

需要 Python 3.10+，以及构建 `deepseek_recipe` 原生扩展所需的固定 Rust 工具链、
OpenCV 和编译工具，详见[开发环境](../docs/development.md#native-dependencies)和
[wheel 编译说明](../docs/build-python-wheel.md)。原生依赖就绪后，从仓库根目录安装：

```bash
cd /public/home/wangxian1/dsv41/deepinfer/codexwork_1128/dcu_recipe
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./deepseek-recipe-python -r server-py/requirements.txt
```

已有虚拟环境可直接激活；其他检出目录相应修改 `cd` 路径。`.venv`、原生依赖及编译产物不随仓库分发。
此前容器中已有依赖和 wheel 的复用方式见[根目录说明](../README.md#安装或重新编译)。

`deepinfer_app.py` 根据自身文件位置定位仓库根目录，默认加载
`static/tokenizers/v41/tokenizer.json`，不依赖当前工作目录。

| 配置 | 默认值 | 用途 |
|---|---|---|
| `DEEPINFER_RECIPE_BACKEND` | `http://127.0.0.1:18180` | 兼容 DeepInfer 引擎地址，末尾 `/` 会被移除 |
| `DEEPINFER_RECIPE_BACKENDS` | 未设置 | 逗号分隔的同构后端 URL，设置后优先于单一地址 |
| `DEEPINFER_RECIPE_CONCURRENCY` | `1` | 每个后端允许同时转发的生成请求数，取正整数 |
| `DEEPINFER_RECIPE_TOKENIZER` | 仓库内 `static/tokenizers/v41/tokenizer.json` | V4.1 tokenizer 文件，可用绝对路径覆盖 |
| `DEEPINFER_RECIPE_TIMEOUT` | `21600` 秒 | 一次完整后端生成的等待时间，必须是正有限数 |

## 启动真实推理前端

先启动兼容的 DeepInfer 引擎，并确认其 `GET /health` 能返回 `max_model_len`、
`max_tokens`，`POST /infer` 能接收 token IDs 与图像并返回真实生成结果。
仅有普通 OpenAI 兼容接口的服务不能直接作为此适配器的后端。
引擎启动和接口约定见 [DeepInfer 对接指南](../docs/deepinfer-integration.zh.md)；
其中 `/root/wangxian/...` 路径及 FP8 启动脚本针对原验证容器，在当前超算环境使用前须匹配实际引擎与权重配置。

在另一终端，从仓库根目录启动前端：

```bash
cd /public/home/wangxian1/dsv41/deepinfer/codexwork_1128/dcu_recipe
source .venv/bin/activate
export DEEPINFER_RECIPE_BACKEND=http://127.0.0.1:18180
export DEEPINFER_RECIPE_TOKENIZER="$PWD/static/tokenizers/v41/tokenizer.json"
python -m uvicorn deepinfer_app:app --app-dir server-py \
  --log-config server-py/uvicorn_logging.json \
  --host 127.0.0.1 --port 18177
```

后端地址需从前端所在容器可达；后端在其他容器时修改 `DEEPINFER_RECIPE_BACKEND`。
前端地址和端口由 uvicorn 的 `--host`、`--port` 指定。
也可使用 `bash integration/start_frontend.sh`：脚本默认端口为18177，
可用 `RECIPE_PORT` 覆盖，并通过 `integration/env.sh` 配置虚拟环境和原生库路径；
使用前应确认这些路径适合当前容器。

上述命令和启动脚本均为启动、错误和访问日志添加服务器本地时间，精确到毫秒。
流式请求的访问日志在发送响应头时记录，首字延迟需以客户端收到第一段非空生成文本为准。

### 并发与副本

默认单后端串行。需要并发时，在启动前按需设置以下变量。

```bash
export DEEPINFER_RECIPE_CONCURRENCY=4
# 仅配置多个同构副本时需要下一行
export DEEPINFER_RECIPE_BACKENDS=http://127.0.0.1:18180,http://127.0.0.1:18181
```

聊天与 `/generate` 共用额度。优先选在途请求最少的后端，同等负载时优先匹配最长的历史前缀，其余情况轮转。上述两个副本共可转发 8 个请求，额满后排队。一个流始终使用同一副本，断开即释放前端额度。请只启动一个 uvicorn worker，实际批量执行能力由引擎决定。

后端在 `/health` 声明相同的正数 `prefix_cache_stride` 时，Recipe 自动为纯文本请求启用前缀路由。每个副本最多保留 `prefix_cache_entries` 条摘要（缺省 32），只用于选路。命中数由引擎返回，Chat 查看最终 `usage.prompt_cache_hit_tokens` 和 `usage.prompt_cache_miss_tokens`，`/generate` 查看结束事件的 `meta_info.cached_tokens`（旧引擎未上报时为 `null`）。

## 健康检查和请求

```bash
curl -sS http://127.0.0.1:18177/health
curl -sS http://127.0.0.1:18177/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-flash","messages":[{"role":"user","content":"中国的首都是哪里？"}],"max_tokens":32,"temperature":0}'
```

健康检查保留 `backend`（首个后端），多副本时另列 `backends`。前端的 `engine_mode` 为 `serial` 或 `concurrent`，`backend_concurrency` 为单副本额度，`backend_inflight` 按配置顺序列出在途数。后端不可达或能力不一致时健康检查返回 503。支持以下接口：

- `POST /v1/chat/completions`
- `POST /v1/responses`
- `POST /v1/messages`

接受模型名称 `deepseek-flash`、`DeepSeek-V4.1-Flash`、`deepseek-v41`，默认关闭思考模式。
图片通过 Chat Completions 的 `image_url` 提供；前端解析后将图像字节以 base64 发送给引擎。
完整图像请求见[对接指南](../docs/deepinfer-integration.zh.md#请求)。

## Chat 思考、采样和工具调用

```bash
curl -N http://127.0.0.1:18177/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model":"deepseek-flash",
    "messages":[{"role":"user","content":"北京现在多少度？请调用天气工具。"}],
    "chat_template_kwargs":{"enable_thinking":true},
    "reasoning_effort":"low","temperature":0.7,"top_p":0.9,"top_k":32,
    "max_completion_tokens":512,"stream":true,
    "tools":[{"type":"function","function":{"name":"weather","parameters":{
      "type":"object","properties":{"city":{"type":"string"}},"required":["city"]
    }}}],
    "tool_choice":"auto"
  }'
```

- 思考默认关闭。可传 `thinking: {"type":"enabled"}`、`enable_thinking: true` 或示例中的模板参数，关闭时用 `disabled` 或 `false`。显式开关优先于 `reasoning_effort`，后者也接受 `reasoning.effort`。同一开关传入矛盾值返回 400。OpenAI Python SDK 可用 `extra_body` 传扩展字段。
- 显式指定的 `temperature`、`top_p`、`top_k`、`seed` 和 `max_tokens`（别名 `max_completion_tokens`）传给引擎。`top_k` 可取 1–4096 或 `-1`（沿用引擎候选集），需要后端声明支持。温度为 0 时贪心生成。输出上限包含思考和工具参数。
- 启用思考时用 `tool_choice: "auto"`。关闭思考后还可用 `required` 或指定函数。`none` 禁用工具。客户端按 `index` 拼接 SSE 中的 `delta.tool_calls`，等到 `finish_reason: "tool_calls"` 后校验并执行。下一轮原样追加 assistant 消息（保留 `reasoning_content` 和 `tool_calls`），再为每次调用追加 `{"role":"tool","tool_call_id":"对应的调用 ID","content":"工具结果"}`。服务不会执行函数。
- `strict: true` 校验工具参数，`parallel_tool_calls: false` 限制每轮至多一次调用。`response_format` 可用 `json_object`（提示词需包含 JSON）或 `json_schema`。这些检查在生成后进行，未启用逐 token 约束解码。SSE 暂存需要校验的部分，校验失败返回错误事件，非流式返回 502。

## 本机原始 token 生成

在启动前设置 `DEEPINFER_RECIPE_ENABLE_GENERATE=1`，并在 uvicorn 命令中添加
`--no-proxy-headers`。默认不注册 `POST /generate`。仅允许回环客户端访问，勿将此路径转发到外网。
后端需在健康信息中声明 `token_ids`、`ignore_eos` 和流式能力。

```bash
curl -N http://127.0.0.1:18177/generate -H 'Content-Type: application/json' \
  -d '{"input_ids":[123,456],"sampling_params":{"max_new_tokens":32,"temperature":0,"ignore_eos":true},"stream":true}'
```

该入口将输入 ID 原样交给 `/infer_stream`，不加模板或 BOS。
每条 SSE 的 `meta_info.completion_tokens` 为累计输出数，`token_id` 即时传递原始 ID（含 EOS）。
结束事件包含 `output_ids` 和 `meta_info.finish_reason`，随后发送 `[DONE]`。
日志 `RECIPE_GENERATE` 记录请求 `id`、从 0 开始的副本序号 `backend_index`、等待前端额度的 `wait_s`（不含健康检查和校验），以及从取得额度到首个 ID 的 `first_s`（含后端排队）。时间单位为秒。

## 聊天接口执行方式和限制

- 前端用 `DeepseekV41Encoding` 编码 prompt，要求恰有一个前导 BOS，再把 token IDs 交给引擎。
- 每次请求先读取引擎健康信息，按上下文容量和引擎输出上限解析 `max_tokens`；显式超过引擎上限会报错。
- `stream=false` 通过 `/infer` 返回 JSON。后端健康信息包含 `token_streaming: true` 时，`stream=true` 通过 `/infer_stream` 接收增量 token，再编码为客户端 SSE。旧版后端沿用缓冲 SSE。可用 `curl -N` 查看输出。
- 当前不支持协议 logprobs、正则约束、思考 token 预算和非默认的重复、频率或存在惩罚。
- 后端只返回 token IDs；适配器按 token ID 处理实际结束 EOS 并计入用量，其余 token 由 recipe 的 Rust StreamProcessor 解码和解析，不依赖后端 raw_text。

更多接口细节与原环境验证范围见[对接指南](../docs/deepinfer-integration.zh.md)。


## Prefill 采样

采样仅支持单一后端且 `DEEPINFER_RECIPE_CONCURRENCY=1`。多副本或并发模式请先取消设置 `DEEPINFER_PREFILL_CAPTURE_DIR`。

前端和 DeepInfer worker 设置相同的 `DEEPINFER_PREFILL_CAPTURE_DIR`。后端需安装匹配的采样 hook、将请求路由到首个 CP 组，并按 `armed.json` 写出各 rank 的 `rank-N.json` 或 `rank-N.json.gz`，并写出 `rank-N.clock.json`。采样时用单个 uvicorn worker 监听 `127.0.0.1`，保持服务空闲并串行发送一条请求。

```bash
curl -fsS -X POST http://127.0.0.1:18177/start_profile \
  -H 'Content-Type: application/json' -d '{"tokens":130000}'
# 发送一条编码后恰好为 130000 token 的推理请求，等待结束
curl -fsS -X POST http://127.0.0.1:18177/stop_profile
```

`tokens` 是引擎实际接收的输入 token 数。采样输出位于 `$DEEPINFER_PREFILL_CAPTURE_DIR/captures/<id>/`。省略环境变量时，采样控制接口关闭。

## 130K / 260K 原文复测

此入口仅用于两条归档原文。普通 `deepinfer_app:app` 不注册复测接口。DeepInfer 需在本机以 `--host 127.0.0.1 --enable-raw-benchmark` 启动，并支持二进制 `/infer_raw_stream_benchmark`。

在仓库根目录执行，`MODEL_DIR` 指向模型权重目录。输入用模型 tokenizer，输出用 Recipe 的 V4.1 tokenizer。

```bash
export DEEPINFER_RECIPE_BACKEND=http://127.0.0.1:18180
export DEEPINFER_RAW_TOKENIZER="$MODEL_DIR/tokenizer.json"
export RAW_BENCHMARK_DIR="$(mktemp -d)"
python -m uvicorn recipe_raw_benchmark_app:app --app-dir server-py \
  --host 127.0.0.1 --port 18189 --workers 1 --no-proxy-headers
```

在另一终端设置 `REQUEST` 为原始请求 JSON 的路径，保留原文，每次使用新的 UUID。

```bash
curl -fsS http://127.0.0.1:18189/raw_benchmark_health
id=$(python -c 'import uuid; print(uuid.uuid4())')
jq --arg id "$id" '.model="deepseek-flash" | .cache_salt=$id' "$REQUEST" |
  curl -fsSN http://127.0.0.1:18189/v1/raw/completions \
    -H 'Content-Type: application/json' -H "X-Request-ID: $id" --data-binary @-
```

原文直接分词，不加聊天模板。前端核对原文和 token ID 哈希，串行发送小端 uint32，固定生成 16 token。成功记录写入 `$RAW_BENCHMARK_DIR/recipe_responses.jsonl`。客户端 TTFT 以首个非空文本 SSE 为准。请单独核对引擎完整 Prefill 记录，UUID 仅用于请求去重。

## 关闭

前端终端按 Ctrl+C。需要关闭配套引擎时，对实际后端地址调用：

```bash
curl -sS -X POST http://127.0.0.1:18180/shutdown
```

等待模型进程退出并归还显存。服务的访问控制与图片获取配置见
[部署说明](../docs/development.md#example-servers)。
