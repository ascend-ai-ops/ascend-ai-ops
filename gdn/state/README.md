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

## 首轮证据与保留风险

[GitHub Actions 52468354794](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52468354794)
在 Neoverse-N2 和 Xeon 6975P-C 完成。补丁、工作流与消费程序对应提交
`468ff4259351f663b928bfa34c9bfc918d957d0d`。[制品清单](evidence/index.json)记录两份 ZIP 的提交和 SHA-256。
两端的八组 TTIR 和八组适配后 IR 各自同名文件逐字节一致，合并保存一份[编译输出](evidence/ir)。
原始统计见 [Arm 消费](evidence/aarch64/consume.json)、[x86 消费](evidence/x86_64/consume.json)、
[Arm 编译](evidence/aarch64/lower.json)与 [x86 编译](evidence/x86_64/lower.json)。

| 两行 FP32 预填充，一热一冷 | 原版 | 候选 |
| --- | ---: | ---: |
| 每次 gather 或 scatter 的逻辑程序数 | 1024 | 128 |
| gather 实际解引用的初态标志与索引元素合计 | 1536 | 192 |
| scatter 实际解引用的索引元素 | 1024 | 128 |
| gather 缓存读取与输出写入 | 2 + 4 MiB | 2 + 4 MiB |
| scatter 来源读取与缓存写入 | 4 + 4 MiB | 4 + 4 MiB |

逐次地址检查覆盖非连续的标志和行号、步长额外 13 个元素的状态页，以及步长额外 7 个元素的写回来源。
一条 64 token 的热请求和一条 17 token 的冷请求写回后分别再读一个 token。
同架构改动前后读出和完整物理页哈希均相同。跨架构两次物理页哈希相同，FP64 读出哈希不同，
各自对参考读出的最大绝对误差不超过 2.78e-8，物理页不超过 1.50e-8。
另验了 1025 元素尾块和可精确表示的 FP32→BF16→FP32。尚未覆盖 BF16 成为缓存本体的组合。

[原版 gather](evidence/ir/original-fp32-gather.mlir)包含动态 subview。
[候选](evidence/ir/candidate-fp32-gather.mlir)热分支固定拷贝 8192 个元素，冷分支没有行号和缓存读取。
但零张量的 linalg.fill 位于 scf.if 之前，[BF16 输出](evidence/ir/candidate-cast-gather.mlir)同样如此。
单个程序可能多构造 32 KiB 或 16 KiB 零数据。后续 CANN 是否消除它尚未知。
先在编译阶段解决这项风险，再决定是否上机。上述解释器计数无法测得 DRAM 事务、设备启动次数或时延。
