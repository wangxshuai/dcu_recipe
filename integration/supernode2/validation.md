# 双节点 CP8 Recipe 在线验证

2026-12-07，p8c0 / p8c1 各四张 BW1300_LC，容器均为 `wangxian-deepseekv41-rdma`。
DeepInfer 基于 `supernode_2`，配套分支 `codex/supernode2-recipe-engine`；
Recipe 基于 `main`，配套分支 `codex/supernode2-deepinfer-frontend`。

## 安装与部署

- Recipe0.2.0，Python3.10、Rust1.97.1、OpenCV4.12.0、Pillow11.3.0；两节点均验证 native import。
- 共享工作目录：`/public/wangxian/recipe-supernode2-20261207`。
- 本次完整运行目录：`/public/wangxian/recipe-supernode2-20261207/logs/online-final-20261207`。
- Recipe 是唯一请求入口：`http://p8c0:18080`。node1 只运行模型 worker。
- 私有 Unix socket：`/tmp/wangxian-recipe-supernode2/engine.sock`，目录0700、socket0600；引擎不开放 HTTP TCP端口。
- CP8 / EP8 / DP1，上下文262176、chunk64000、输出预算上限4096；输入与输出合计受上下文限制。
- 临时安装代理和 SSH 反向转发已关闭，完整回归通过本机私有通道执行。
- 原生扩展 SHA256：`a9568b308d1550a69456aa7423a177a4e40ca7fe4a2cb5b759e1190d1b1a9feb`。GPU C++扩展没有变更，Python 与扩展均从当前引擎 checkout 加载。

## 自动化检查

Recipe 89项 Python/native/frontend 测试、DeepInfer 9项 CPU 测试、3项真实 HIP测试，共101项通过。
HIP测试覆盖 FP32/BF16 带/不带 bias 的矩阵计算、无 clamp SwiGLU数值、完整32层视觉编码器。
新增 CLI 测试验证模型先初始化、后建立监听，以及初始化/生成/关闭始终在同一调用线程。
所有新增 shell 入口语法检查通过。

CPU测试中的 fake 引擎是明确隔离的测试替身；下表为真实模型和双节点GPU执行。

## 真实在线回归

共18项通过：14次真实生成与4项错误输入/旧路由检查。
三种协议均覆盖JSON/SSE；另覆盖多轮、普通工具调用及结果回传、胡萝卜/排骨图片和错误后的恢复。
两档长文均检索开头/中间/末尾的三个不同代码，共6/6正确，响应usage与Recipe实际编码长度一致。

表中秒数为完整请求耗时，包含prefill、全部输出decode、协议处理及冷启动编译等开销；不作为六档单token TTFT基准。

|检查|HTTP|实际输入token（长文）|完整请求秒|
|---|---:|---:|---:|
|chat-completions-json|200|—|2.755|
|responses-json|200|—|0.766|
|messages-json|200|—|0.758|
|chat-completions-sse|200|—|0.757|
|responses-sse|200|—|0.758|
|messages-sse|200|—|0.755|
|multi-turn|200|—|1.216|
|tool-call|200|—|10.630|
|tool-result|200|—|3.733|
|image-carrots|200|—|5.813|
|image-ribs|200|—|2.913|
|bad-model|400|—|0.002|
|bad-output-budget|400|—|0.057|
|bad-context-budget|400|—|0.474|
|removed-legacy-route|404|—|0.002|
|retrieval-8000|200|7992|4.407|
|retrieval-260000|200|259992|17.869|
|text-after-errors-and-long|200|—|0.762|

引擎对输入、输出预算、token范围、采样值、图片字节/尺寸和展开后的图片上下文进行检查。
权重tokenizer的图片标记129264在Recipe内存中统一别名，权重文件不变。
视觉编码器在HIP上采用原生BLAS和FP32中间值的无clamp SwiGLU，文本内核及EP/CP算法未改动。

## 使用范围

服务保持单worker串行执行；SSE在完整生成后发送，不是逐token实时输出。
本次有效请求的最大输出预算为128，工具调用和结果回传均实际通过；4096是配置上限，本次未跑满4096输出。
严格schema、JSON/正则约束和协议logprobs没有启用，Recipe也不执行外部工具。
部署与手动请求见 [启动说明](README.md)。原始响应、两节点日志、监听/进程检查和环境记录保存在上述运行目录；机器可读摘要见 [validation-summary.json](validation-summary.json)。
