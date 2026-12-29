# 从单行解码输入到物理槽位

单卡 V2 入口在 [prepare_inputs 后立即调用 prepare_attn](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/model_runner.py#L2066-L2084)。
`source_slot.load(root, candidate)` 返回 AscendBlockTables 类、未绑定的
[GPUModelRunner.prepare_attn](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/model_runner.py#L1784-L1804) 与 Ascend Triton 算子模块。
调用方通过 `__new__` 提供表、指针及缓存，用 `prepare_attn(runner, input_batch)`
交接 [动态行号](../dispatch.md)、位置、查询边界和设备计数。候选加载时临时设置
`VLLM_ASCEND_SINGLE_SLOT=1`。原版与候选各用独立源码树，固定五个源文件并保留
[vLLM 的许可](../../../../LICENSE.vllm)和原文件声明。

- 无 PCP、CP_SIZE=1、一个请求、一个有效 token、图长 1。先调用上游
  [gather_block_tables](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/block_table.py#L177-L228)，核对目标块表与旧批次遗留行。
  [原始指针加载](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/buffer_utils.py#L411-L415)声明 16 对齐，必须保持底层表存活与对齐。
- 再用 [Ascend 的槽位方法和视图缓存](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/block_table.py#L70-L135)。
  每组完整工作区为 512 项 int32，批次只取得首项视图。映射读的是状态池的源表。
  启用组的槽位等于当前行、当前位置所在块的物理块号乘块大小，再加块内偏移。
  禁用组不按 token 索引循环状态表。其首项与所有组的 511 项尾部必须为
  [PAD_SLOT_ID = -1](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/attention/backends/utils.py#L55)。
- 逐步核对两版全部表、完整工作区、有效视图及存储地址，改变状态池行号并跨越块边界，
  排除旧值残留。槽位内核对负行号的屏蔽不能直接推广至上游 gather。
  [原槽位内核](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/ops/triton/block_table/compute_slot_mappings.py#L91-L117)经 FP32 读取块号，若直接按整数读取，
  超出 FP32 精确整数范围时可能产生差异。[候选](slot.patch)保留原版转换顺序。
  CPU 解释器只核对数据流，不证明设备收益。
