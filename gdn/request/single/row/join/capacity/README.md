# 将单行块表收集推广到服务容量

## 目标与适用条件

[先前的 512 项工作区](../README.md)检查了只有一组进行按 token 寻址的情况。
[固定的 vLLM 参数入口](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/engine/arg_utils.py#L3228-L3260)
在其他设备分支给 API 服务 2048 和离线 LLM 8192 的初始预算，较高显存档还会增大。
[显式配置、模型长度、吞吐模式等](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/engine/arg_utils.py#L3418-L3479)
会改变最终值。[V2](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/model_runner.py#L266)
把调度上限交给[插件的块表分配](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/patch/worker/patch_model_runner.py#L122-L136)。
一个活跃请求不能推出 512 项容量。实验保留四个请求槽的输入生产者，工作区和输入缓冲同时设为
2048 或 8192，不要求用户调整运行时容量。

[Qwen3.5 的状态形状](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/models/qwen3_5.py#L399-L434)
由 GDN 路径给出。[MambaManager](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/core/single_type_kv_cache_manager.py#L2078-L2090)
继承[基类的启用状态](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/core/single_type_kv_cache_manager.py#L58-L62)，
[组配置](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/kv_cache_interface.py#L883-L891)还要检查层布局。
[循环缓存](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/core/single_type_kv_cache_manager.py#L1784-L1796)禁用按 token 的寻址。
本次使用两组都启用的合法配置。前缀缓存打开时，Mamba 的
[位置表宽度](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/core/single_type_kv_cache_manager.py#L2151-L2172)
按模型最大长度向上取整。不能把它和驻留状态块数或当前请求有效列数混用。

## 数据交接与最小验收

[非 dummy 分支](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/model_runner.py#L2055-L2083)在输入准备后调用
`prepare_attn`，之后才进行状态预复制。保留两组块表包括旧的空块，随后交给原有消费者。
仍排除 PCP、滑窗、非标准输入、草稿、预填充与被填充的图。
[插件的图边界](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_runner.py#L1176-L1199)决定请求行和位置形状，
达到一行一项即可，与实际图枚举分开判断。没有在设备上捕获图或运行 Mamba 的预复制。

每组的第 0 个程序收集活动行并写槽位的前 512 项，后面各段独立写 512 个 PAD。
脏行清理程序紧接最后一段，每个程序只清一行。网格第二维为
`容量 / 512 + max(0, 旧脏行数 - 1)`，不将两个数量相乘。各组的块表仍可跨多个 1024 列拷贝窗口。
当前只接纳 512 的正整数倍且不超过 16384 的工作区，超出时交还上游。保留目标表旧尾列，
状态组不能因为启用了槽位映射就改为用槽位号索引实际页。发送次数减少不保证物理指令或设备时延下降。

1. GitHub 的 AArch64 和 x86-64 用 2048 容量各跑同机 64 行预填充与 15 步解码。
   上游和候选的注意力提交分别应为 32 和 17，检查两组槽位、目标块表、选中页以及全部反馈。
2. 用 8192 容量从三行缩至一行，改变请求行，在位置 127、128 之间越过一个 128-token 块。
   使用不同的块号，保留已释放状态的空块。逐项核对整个槽位、旧脏行和目标表旧尾列。
   两个案例采用可复现的合成页号和 128-token 块大小，不代表线上配置。
3. 在独立进程验证两组真实实参共享动态容量的 910B2 签名，导出 TTIR 与适配器。
   只检查有界数据流和提交，未测 CANN、设备吞吐及真实调度占比。

[本层源码补丁](join.patch)从固定版插件或已应用单行与行号补丁的插件开始，直接替换上一级
`join.patch`，不能叠加。加载前设 `VLLM_ASCEND_JOIN_TABLE_SLOTS=1`，清除后重启并重新捕获图回退。
沿用[许可声明](../../../../../LICENSE.vllm)。

## 主线复用

按[工作流](../../../../../../.github/workflows/gdn-capacity.yml)应用行号生产补丁、行号观测补丁和
上级 `observe.patch` 中的 `single/run.py` 变更。之后使用与 `single.run` 相同的模块实例。
在安装调度并完成 `single.variants(root)` 或 `flow.verify_worker(root)` 后调用以下代码。
`prepare` 指同目录的 [prepare.py](prepare.py)，`engine` 由调用方构建。

```python
baseline, candidate = prepare.workers(root, single.req, classes["single"])
cls, module = candidate
with prepare.drive(single.req, module, candidate=True, capacity=2048) as trace:
    result = single.run(cls, buffers, state, gate, flatten, True, engine)
```

`trace["indices"]` 是本次收集表中状态页的列视图，下一次调度会原位覆盖。应在同一次
`consume_attn` 返回后、下一次调度前交给卷积，保留记录时单独复制快照。
`trace["records"]` 存放已固定的物理页、槽位、位置和完整摘要，不含可变视图。
`trace["launches"]` 记录各次调用。`trace["batch"]` 和 `trace["state_table"]` 可直接交给同一步的元数据构造器。
仅 `prepare.snapshot(trace)` 选出的记录应写入 JSON。与基线配对时使用 `baseline` 和 `candidate=False`。
基线和候选只对准备阶段做替换，后续状态读写仍走相同函数。CPU 解释器从张量取值的断言
和摘要生成仅用于实验，没有加入生产补丁。

稳态两个组各有一个请求时，原版的收集和映射一共发出 6 个逻辑程序。
候选在 2048 容量发出 8 个，8192 容量发出 32 个。原版填充任务用 1024 项循环，
候选增加可并行的程序数量并保留完整 PAD 写入。只减少主机提交，实际是否得益需独立测量。

## 双架构结果

[GitHub 52664856573](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52664856573)
通过两组的 2048 项完整反馈和 8192 项跨页边界验收。[原始记录](evidence/index.json)
保留两端 TTIR，去掉解释器临时目录名和 slot 子目录名后相同。
[Ascend910B2 适配器输出](evidence/generated/candidate.mlir)逐字节相同。
首次验证时，观察器恢复整个模块字典，误删了解释器在首次调用时加入的全局对象；
当前仅恢复被替换的入口。生产补丁未因此修改。
