# GDN 状态页调度

## 入口和验收

固定 [vllm-ascend 5275f4b 的预填充分派](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L1278-L1326)。
入口是两条有页间填充的状态记录，包含一条有初态、一条冷启动。经真实 Triton gather 进入
TileLang A2 已生成的门控代码 CPU 回放及 GDN 逐步递推，scatter 写回不同的物理页。
下一 token 重新从物理页读入，检查读出向量和最终缓存。解码重读是消费者契约检查，
生产 decode 有自己的索引内核。逐步 FP64 递推作数值校验，不代表 FLA 分块实现或模型延迟。

仅在 GitHub 托管的 AArch64 和 x86-64 上执行。两端需同时满足以下条件。

- 基线与候选的读出、物理缓存逐位一致，且与独立按行读写和参考门控一致到给定误差。
- 冷启动不读取索引或缓存，仍写零并回写新状态。非连续索引、页间填充和未选页保持语义。
- FLA 入口保留缓存精度。显式 FP32 转 BF16 另验，不用解释器截断替代硬件舍入验证。
- 两版都用 Triton-Ascend 降到 910B2 的 ttadapter，核对真实分块、类型和控制流。
  不将逻辑程序数、静态 IR 或解释器计时折算为设备加速。

## 原理

[上游状态内核](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/ops/triton/mamba/state_index.py)
每 1024 个元素重新取一次行元数据。对 1 或 2 行、每行 32×128×128 的 FP32/BF16 状态，
每个程序改为连续处理 8192 个元素，单行仍有 64 个逻辑程序。一次 FP32 输入加 BF16 输出的
数据量为 48 KiB，实际 UB 分配、并行度和 block batching 依赖设备编译器。行号乘法继续用
64 位，整块 gather 使用单个初态分支，冷行整块写零，通用路径保留掩码。行数据字节数不变。其他形状或批量继续走原分块。
