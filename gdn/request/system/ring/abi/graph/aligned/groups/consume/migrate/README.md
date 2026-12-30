# 用 vLLM 原版预拷贝衔接三组 GDN 消费者

## 入口与验收

在 GitHub 的 x86-64 和 AArch64 上复用[消费驱动](../README.md)的依赖和三个观察补丁，
执行 `TRITON_INTERPRET=1 python -u run.py <结果目录>`。读取本架构归档的分组表和
消费结果，只执行一次候选的 127、128 两步。输出 `migrate.json`，不重新执行基准。
迁移执行遇到异常时，写入 `migrate-failed.json` 记录位置、已调用的内核和原始错误，
再向工作流报告失败。

1. 沿用前一轮三层各自的缓存。用[原版 V2 预处理](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/model_states/mamba_hybrid.py#L187-L232)
   按批次行 0 的 `idx_mapping` 找请求槽 2，读取该槽的计算进度。位置 127 留在第 0 列，无页改变。
2. 位置 128 时，批次表只留新页，独立的请求槽表同时保留旧页和新页。
   [上游上下文](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/mamba_utils.py#L951-L1123)
   从每组首层的卷积和递推视图生成地址、步长及长度，按组绑定两类表指针。
   [预处理和预拷贝内核](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/mamba_utils.py#L516-L654)
   将运行列从 0 改为 1，使用请求槽表把页 3、5、7 复制到 11、13、17。
   各目标页必须等于 127 步更新后的原页，所有其他页必须未动。
3. 调用三组合并的 V2 元数据准备，交给原版 FLA UPDATE 和 Triton 递推。
   新旧页、输出和状态摘要逐步对齐[既有回执](../evidence/)。迁移失败时不以主机复制替代。

## 范围

默认只测固定 vLLM 参考实现，预处理块宽为 256，迁移块宽为 1024，
[预拷贝网格](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/mamba_utils.py#L1162-L1207)
为 `(1, 6, 16)`。使用非投机单请求、零偏移、连续通道布局。夹具提供三组各一层的
缓存、分组描述、复制类型标记与输入表，关闭 ReplaySSM，跳过设备初始化和模型加载。
保留上游 `_copy_mamba_state_block` 和 `_memcpy_u64_tiled` 的实际地址计算和传输。
上游许可沿用 [vLLM Apache 2.0](../../../../../../../../../LICENSE.vllm)。

单独测试插件时，通过 `main(root, out, configure)` 在执行前调用 `configure(root, ref)`。
回调可以替换 `ref.precopy_mamba_align_fused_kernel`、`ref._TEMPORAL_TILES` 或预处理入口，
并返回用于报告的可序列化标识。两种实现的证据分开。默认结果不能代表 Ascend 覆盖版本、
NPU 硬件执行或性能。

## 结果

[GitHub 52680996506](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52680996506)
的 [Arm](evidence/aarch64/migrate.json) 与 [x86](evidence/x86_64/migrate.json)
通过。第 127 步未改任何页，第 128 步只迁移三个目标页。两步均接到原消费者，
读出和写回摘要与已有记录吻合。该参考网格与[插件实际覆盖版本](ascend/README.md)分开。
