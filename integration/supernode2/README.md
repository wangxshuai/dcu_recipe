# p8c0 / p8c1：Recipe 唯一在线入口

此配置与 DeepInfer 的 `supernode_2` 引擎 API 配套，使用两节点各四卡
CP8 / EP8 / DP1。GPU 内核沿用已验证的 TTFT 优化配置。

```
客户端 → Recipe :18080 → 本机私有 Unix socket → DeepInfer token-only API
                                                    └─ p8c1 模型 worker（IB）
```

Recipe 负责三种协议、聊天模板、Rust 分词、图片获取/预处理、输出 token 解码与工具调用解析。
`server-py/engine_worker.py` 也属于 Recipe；它在主线程调用 DeepInfer 引擎，后台线程仅负责私有传输。
DeepInfer 没有在线请求 HTTP 入口。私有 socket 为0600、所在目录0700，不监听 TCP；node1 不启动 API。

## 安装

共享工作目录为 `/public/wangxian/recipe-supernode2-20261207`，其下包含
`dcu_recipe`、`deepinfer`。两节点继续使用 `wangxian-deepseekv41-rdma` 容器、宿主网络和现有 IB 挂载。
权重只读目录为 `/public/ai_data/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8`。

原生依赖安装步骤见 [开发环境](../../docs/development.md) 和
[wheel 构建](../../docs/build-python-wheel.md)。本部署使用 Rust1.97.1、OpenCV4.12.0、Python3.10，
工具链在 `.build-deps`，前端使用 `.venv`。wheel 的 rpath 指向当前 OpenCV 前缀；保留该目录，不把该 wheel 当成独立跨机器包。
GPU worker 使用容器原 Python/Torch/Pillow，DeepInfer `_C` 和 `_so` 依赖须位于对应 checkout。

## 启动

每次选用新的共享 `ENGINE_SESSION`，两节点设置为完全相同的绝对路径。
不要重用包含 `cp8-workers.pkl` 的目录。以下在容器内执行（分别打开终端）。

```bash
export DEEPINFER_REPO=/public/wangxian/recipe-supernode2-20261207/deepinfer
export ENGINE_SESSION=/public/wangxian/recipe-supernode2-20261207/logs/manual-001/session
export MASTER_ADDR=172.20.2.81 MASTER_PORT=29571
cd /public/wangxian/recipe-supernode2-20261207/dcu_recipe
# p8c1：只启动四个远端模型 worker
NODE_RANK=1 bash integration/supernode2/start_engine.sh
# p8c0：另一个终端，使用相同环境与 session
NODE_RANK=0 bash integration/supernode2/start_engine.sh
```

每卡至少110GiB空闲，启动器会校验；node1 可先启动等待 node0 写入配置。
node0 打印 `RECIPE_ENGINE_READY` 后检查私有通道，再启动前端：

```bash
curl --unix-socket /tmp/wangxian-recipe-supernode2/engine.sock http://engine/health
RECIPE_HOST=0.0.0.0 bash integration/supernode2/start_frontend.sh
```

`0.0.0.0` 使集群内可通过 `http://p8c0:18080` 请求；脚本默认127.0.0.1。
模型别名 `deepseek-v41`、`deepseek-flash`、`DeepSeek-V4.1-Flash`。默认上下文262176、chunk64000、输出上限4096；实际输入加输出预算必须不超过上下文，图片按模型展开后再校验。
可通过 `ENGINE_CONTEXT`、`ENGINE_MAX_TOKENS`、`ENGINE_CHUNK_TOKENS` 调整引擎限额，
`RECIPE_PORT`、`RECIPE_HOST`、`DEEPINFER_RECIPE_UDS` 调整前端连接。
分词器默认读取同一权重目录的 `tokenizer.json`，可用 `DEEPINFER_RECIPE_TOKENIZER` 显式指定。
该 checkpoint 的129264写作 `<｜deepseek_image｜>`，Recipe 使用 `<｜image｜>`；加载时只在内存中统一这一 added-token 别名，ID与BPE不变，不写回权重文件。

## 请求

```bash
curl -sS http://p8c0:18080/health
curl -sS http://p8c0:18080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v41","messages":[{"role":"user","content":"中国的首都是哪里？"}],"max_tokens":64,"temperature":0}'
```

另外支持 `/v1/responses`、`/v1/messages` 和三种协议的 `stream:true`。
当前仍为单 worker 串行生成，SSE 在模型完整生成后发送，并非逐 token 实时流式；因此多 token 的首个 SSE 到达时间包含完整 decode。
普通工具支持 auto/required/指定函数和工具结果回传，但 Recipe 不执行外部工具。
严格 schema、JSON/正则约束及协议 logprobs 没有启用，返回明确错误。
前端默认限制请求体32MiB、每次最多四张图；私有输入也校验 BOS、token范围、采样值、图片字节和尺寸。
客户端断开不会中止正在运行的 GPU 调用；引擎完成后释放占用，过早重试可能返回429。

停止时先结束前端 uvicorn，然后在 p8c0 发私有管理请求：

```bash
curl --unix-socket /tmp/wangxian-recipe-supernode2/engine.sock -X POST http://engine/shutdown
```

等待两节点 worker 退出、显存释放，再用新 session 启动。外部前端不提供 shutdown 或旧 `/generate`、`/v1/completions` 路由。

## 验证

```bash
PYTHONPATH=server-py .venv/bin/python -m pytest -q deepseek-recipe-python/tests server-py/tests
```

这些 CPU 测试使用真实 Rust 编解码与显式 fake 引擎，不能代替实际 GPU 验证。
真实在线回归、运行目录、结果与两侧提交号另记录在 `validation.md`。
主仓库原有 BW1000/TCP 适配仍可按其专用文档使用；本 CP8 配置始终选择私有 socket。
