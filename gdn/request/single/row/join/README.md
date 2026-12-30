# 一次提交准备单行注意力的两张表

[动态行号生产者](../README.md)返回的请求行、token 位置和查询边界已在同一流发布。
[标准 V2 执行入口](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/model_runner.py#L2066-L2083)
随后进入 [prepare_attn](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/model_runner.py#L1784-L1804)。
[收集内核](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/block_table.py#L291-L347)
向批次表写入活动行并清理较大批次留下的脏行。
[槽位内核](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/ops/triton/block_table/compute_slot_mappings.py#L56-L117)
读取同一份请求池源表，直接写入图使用的 int32 工作区。
两个目的地址互不重叠。沿用原始行号映射的发布边界，每组第零个程序执行这两项任务，
其余程序只清理旧脏行。所有程序都不读取本次提交中其他程序的写入。

## 入口和约束

在固定 Ascend 插件 5275f4bf 上应用 [join.patch](join.patch)。与[先前的单槽位补丁](../slot/handoff.md)
互斥。导入前显式打开 `VLLM_ASCEND_JOIN_TABLE_SLOTS=1`。只处理无 PCP、CP_SIZE=1、
无滑动窗口、单个真实解码请求、图长与有效长度均为一、每组 512 项槽位工作区的标准路径。
仍使用固定版本初始化的连续行表、指针数组和有效的请求索引，沿用[已有许可](../../../../LICENSE.vllm)。
保留源表块号的 FP32 往返、块内偏移、禁用组的整行 PAD 和启用组其余 511 项 PAD。
不符合条件时回到上游两次提交。关闭开关后重启 worker 和重新捕获图即可回退。

[worker 注册](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/patch/worker/patch_block_table.py#L24-L36)
将非 310P 入口的 `model_runner.BlockTables` 绑定到 `AscendBlockTables`。
[实际缓存初始化](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/patch/worker/patch_model_runner.py#L122-L136)
把 `self.max_num_tokens` 传入槽位分配器，按组提供块宽、是否启用映射和滑动窗口配置。
部署核对的是工作区总容量 512，和这一步调度的一个 token 分开判断。
不建议为命中此分支改变服务容量。合并后只在组内读取一次源表指针，
行拷贝和槽位取块各自保留一次块号读取，可避免从刚写入的目标表回读。

## 最小验收

在 GitHub 托管的 AArch64 与 x86-64 上复用上一步真实调度和旋转请求，
比对五组输入的完整目标表、槽位、视图地址和跨块位置，包含一次三行缩至一行的脏行清理。
再接通 64 行预填充和 15 步反馈，递推状态页必须来自实际收集的状态组第一列。
预填充仍走原版，15 步解码各少一次注意力准备提交，原版与候选同机输入字段、物理页、
投影输出和后续反馈一致。另在独立 JIT 进程导出 Ascend910B2 TTIR 和适配器，
核对实际绑定的形状与类型。CPU 解释器只验证请求语义。设备仍需观察并行度、
间接寻址、提交成本与实际耗时。

## 双架构结果

[GitHub 52662740454](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52662740454)
在 [Neoverse-V3](evidence/aarch64/joined.json) 和 [Xeon 8573C](evidence/x86_64/joined.json)
通过。五组旋转输入与已有记录一致，每端各自的 16 步请求和表记录一致。
预填充两次、解码各一次，注意力准备提交合计由 32 次变为 17 次。
[适配器 IR](evidence/generated/candidate.mlir)的两份摘要相同。
[Arm TTIR](evidence/aarch64/candidate.ttir) 和 [x86 TTIR](evidence/x86_64/candidate.ttir)
只差临时源码目录名。保留两份原始文件以便验证摘要。

此处容量固定为 512 且第二组禁用。正常 Mamba 组也可以启用槽位映射，实际容量由调度配置
传入。不能仅凭单请求就认为会命中。后续以启用两组的大容量场景为准。
