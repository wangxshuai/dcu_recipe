# BW1000：recipe 统一推理入口

开发根目录为 `/public/home/wangxian1/dsv41/deepinfer/codexwork_1128`。
recipe 位于其下的 `dcu_recipe`，DeepInfer 位于 `deepinfer`，Python 环境相互独立。
前端负责三种协议、V4.1 编码、图像处理及响应解析，后端接收已经编码的 token IDs，
不再添加聊天模板或 BOS。

## 当前依赖

recipe 使用 Python 3.10，仓库内 `.build-deps/rust-1.97.1`、
`.build-deps/opencv-min` 和 `.venv`。OpenCV 4.12.0 只构建 core、imgproc、imgcodecs；
wheel 通过 rpath 使用此 OpenCV 目录，不能移除该目录或把 wheel 当成独立安装包。
编译产物和依赖不随 Git 分发。DeepInfer 继续使用开发根目录原有的 `.venv` 和已编译 GPU 扩展。

新环境的依赖构建步骤见 [wheel 编译说明](build-python-wheel.md)。当前环境若需重新编译：

```bash
cd /public/home/wangxian1/dsv41/deepinfer/codexwork_1128/dcu_recipe
source integration/env.sh
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export RUSTFLAGS="-L$PWD/.build-deps/opencv-min/lib -C link-arg=-Wl,-rpath,$PWD/.build-deps/opencv-min/lib"
maturin build --release --locked --manifest-path deepseek-recipe-python/Cargo.toml \
  -i .venv/bin/python --out .build-deps/wheels --auditwheel skip
python -m pip install --no-deps --force-reinstall .build-deps/wheels/*.whl
python -m pip install -r server-py/requirements.txt
```

## 启动

在 f14r3n18 的 `173.1.16.2` 容器中执行：

```bash
cd /public/home/wangxian1/dsv41/deepinfer/codexwork_1128
python3 deepinfer/deployment/bw1000/launch_recipe_backend.py
```

启动器检查两节点空闲显存，通过已有 SSH 路径启动 f12r2n05 的 `173.4.72.2` 容器，
等待模型加载及原有启动校验。配置为16卡联合服务、EP8/CP1、W4A8驻留权重、
8192-token prefill chunk、最大上下文263168及整段 Decode graph，不采用 P/D 分离。
后端 HTTP 只监听 `127.0.0.1:18180`，控制及通信使用18182和30160端口。
状态、进程信息和日志保存在开发根目录的 `recipe_service_20261207`。
已有健康后端时启动器直接返回，不再重复加载模型。

在同一容器的另一终端启动对外前端：

```bash
cd /public/home/wangxian1/dsv41/deepinfer/codexwork_1128/dcu_recipe
export DEEPINFER_REPO="$(dirname "$PWD")/deepinfer"
export DEEPINFER_RECIPE_BACKEND=http://127.0.0.1:18180
export DEEPINFER_RECIPE_TIMEOUT=21600
export RECIPE_HOST=0.0.0.0 RECIPE_PORT=18177
bash integration/start_frontend.sh
```

工作节点可访问 `http://173.1.16.2:18177`，不使用后端内部端口。
`RECIPE_HOST` 默认仍为127.0.0.1；此环境显式设置0.0.0.0供登录节点访问。

## 请求

登录节点不能直接路由到容器 IP。当前已通过 f14r3n18 建立本地转发，
在登录节点使用 `http://127.0.0.1:18177`。转发失效后，可在登录节点重新建立：

```bash
ssh -fNT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:18177:173.1.16.2:18177 f14r3n18
```

端口已有可用转发时直接复用；不要重复启动。以下请求在登录节点运行，
`--noproxy` 避免环境中的外网代理拦截本地地址：

```bash
curl --noproxy '*' -sS http://127.0.0.1:18177/health
curl --noproxy '*' -sS http://127.0.0.1:18177/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-flash","messages":[{"role":"user","content":"中国的首都是哪里？"}],"max_tokens":32,"temperature":0}'
```

还提供 `/v1/responses`、`/v1/messages`；图片和工具格式见
[前端说明](../server-py/README.md)。后端只返回 token IDs 和推理元数据，
recipe 使用 Rust StreamProcessor 自带的 tokenizer 解码和解析协议标记。
输入聊天模板和编码、输出解码、SSE 及工具解析均由 recipe 完成。
生成输出上限受实际剩余上下文限制，没有固定1024-token上限。
`DEEPINFER_RECIPE_TIMEOUT` 配置一次完整后端生成的等待秒数，默认21600，必须是正有限数。

当前 recipe 适配器按单进程串行调用引擎。SSE 在真实生成完成后发送，
不等同于逐 token 引擎流式；工具标记被解析为调用信息，外部智能体负责执行工具并回传结果。
前端使用单个 uvicorn worker。原先的 FP8 `integration/start_engine.sh` 对应另一个环境，
不用于这里的 W4A8 两节点引擎。

## 关闭

前端终端按 Ctrl+C。在引擎所在容器内关闭后端：

```bash
curl -sS -X POST http://127.0.0.1:18180/shutdown
```

等待两节点模型进程退出、显存归还后再重新启动。启动器为后续启动创建独立运行目录，保留旧日志。

## 2026-12-07 实际验证

Rust 1.97.1、OpenCV 4.12.0 和 recipe 0.2.0 wheel 已在本环境编译、安装并导入。
前端22项单元测试、后端18项测试及34个边界子项、原有26项模型启动校验通过。

最终一轮完成17次真实生成和3项错误检查：三种协议的 JSON/SSE、多轮、
指定普通工具调用及工具结果回传、胡萝卜/排骨图片、约2万字上下文中的三个编号提取、
2048输出预算请求、模型别名、英文回答及错误后的恢复均通过；所有16个 DP rank 均处理过请求。
图片使用相同问题，分别识别为“胡萝卜”和“排骨”。2048预算测试验证预算被接受，
该次短答案实际提前结束，不代表实测生成了2048个 token。

当前普通工具使用提示词和输出解析器，不宣称严格 schema 约束解码；
`strict=true` 工具、JSON/正则约束及协议 logprobs 会被明确拒绝。
SSE 为完整生成后的缓冲传输，未验证并发吞吐或逐 token 引擎流式。
完整响应和状态保留在开发根目录 `recipe_service_20261207`，前后端服务保持运行。
