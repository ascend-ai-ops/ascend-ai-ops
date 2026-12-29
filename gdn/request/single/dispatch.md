# 从调度输出到单请求图描述符

在调用 `request.worker` 前执行一次 `report = dispatch.install(request)`。
原来的 `request.batch(obj, prior)` 仍返回调度输出、批次状态和图描述符。
将返回的 `report` 随结果保存，`calls` 会按调用顺序追加。这里不计时。

固定 vLLM 与 Ascend 的源码及 Git blob 哈希。入口沿用合成的 64 个提示 token
和 15 次单 token 反馈，提供调度输出和已完成的提示长度。由
[Ascend gather](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_runner.py#L1004-L1060)
及父类构造批次。执行
[V2 execute_model 的分派段](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/model_runner.py#L1999-L2047)，
经单卡 DP 入口调用 Ascend 图管理器继承的
[候选构造与选择](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/cudagraph_utils.py#L311-L434)。
上游的 `FULL_DECODE_ONLY` 将解码和混合批次分开。
仅配置 `FULL` 时，按 token 数建的描述符可缺少 `uniform_token_count`，不能据此假定命中单行优化。

验收限定同步单卡、无推测和 LoRA、容量四、已解析的解码捕获行数 1/2/4。
未完成捕获时同一个解码批次必须回落到 `NONE`。假设这些图均已捕获后，
64-token 预填充仍须走 `NONE`，每次解码须取得候选表中的一行 `FULL` 描述符，
每请求一个 token。直接交给输入准备，不改写描述符。
CPU 只模拟捕获完成标志和设备资源，未调用真实调度器、加载权重或捕获、回放 ACL 图。
部署前仍需核对后端解析的实际图配置、图捕获成功情况及 `use_upstream_inputs=False`。
