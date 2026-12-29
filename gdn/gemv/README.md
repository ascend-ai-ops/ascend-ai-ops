# 单 token 的 BF16 门控投影

## 目标和否决条件

只考察 Qwen3.5 稠密 MLP 的一次无偏置投影。M=1，输入宽 2560，ND 权重按
`[18432, 2560]` 存放。前 9216 行是 gate，后 9216 行是 up。
[vLLM 的 MLP](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/models/qwen3_moe.py#L101-L128)
已有一次合并投影，[Ascend 的激活实现](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/ops/activation.py#L37-L40)
也已将 SiLU 和乘法合为一次 `npu_swiglu`。要验证的是能否在向量核内完成投影和激活的交接。

单次读权重为 90 MiB。省下投影中间值的 36 KiB 写和 36 KiB 读，仅相当于权重字节数的
0.078125%。另一个可能收益是减少一次算子边界。两个投影分块共用输入切片，可以减少
TileLang 对照实现的输入加载次数。实际 DRAM 流量、启动开销和 AIV 与 Cube 的速度差距未知。
如需每个 token 重排权重、重复扫描权重、使用额外全局工作区或跨核合并 K 方向的部分和，
或舍入边界和下游输出不能保持，停止推进该方案。CPU 结果不能认定超过 CANN Matmul。

## 入口、交接和验收

在 GitHub 托管的 AArch64 与 x86-64 CPU 上运行 `python gdn/gemv/emit.py results`。
从 [TileLang-Ascend 固定示例](https://github.com/tile-ai/tilelang-ascend/blob/d1c87a487f6075b1299dcbc7c4864b23ef76630e/examples/gemv/example_gemv_v.py)
应用 [补丁](tile.patch)。沿用 history 的 Python 3.12、CPU torch 和两种架构各自的 0.1.4
Ascend wheel。仅生成 A2 的 `original.cc`、`paired.cc`、同名 TIR 和 `gemv.json`。
发行版编译器与固定示例源码独立记录。此步不生成设备二进制。

- 两条路径均接收 BF16 的 `x[2560]` 和 `A[18432,2560]`，用 FP32 做 20 次 K 分片归约累加。
  原示例默认 FP16 行为保持不变。此处 original 是补齐 BF16 输出舍入后的普通 GEMV，
  输出 `y[18432]` 交给独立 SwiGLU。它只作为相同分块的数值和访存对照。
- 配对路径显式选择，按 64 行一组，先后处理间距 9216 行的两个 64×128 权重块，
  复用同一输入切片与权重缓冲区。144 个向量任务各写 64 个 BF16 值。两路投影各自先
  CAST_RINT 到 BF16 再转回 FP32，按 [SwiGLU 示例](https://github.com/tile-ai/tilelang-ascend/blob/d1c87a487f6075b1299dcbc7c4864b23ef76630e/examples/activation/swi_glu_v2.py#L81-L104)
  计算 `gate / (1 + exp(-gate)) * up`，再 CAST_RINT 写 `y[9216]`。
- 在 TIR 和 AscendC 同时核对全局参数、自动工作区、拷贝方向、分块及舍入。
  后续 CPU 消费须回放生成代码，比对两条路径的激活及其下游读出。缺少消费验证时只能确认生成结果。
  非目标形状、量化、LoRA、NZ 权重和分布式切分均留在原有服务路径。

## 许可

上游示例和派生补丁遵循 [Tile-AI MIT 许可](../LICENSE.tilelang)。vLLM 和 vLLM-Ascend
调用链按 [Apache-2.0](../LICENSE.vllm) 标注，仅作为接口依据。此目录不包含模型权重。

## 两条编译路径的证据

[共同输入和输出约定](handoff.md)使用同一个固定版本的 MLP 前向入口和合成权重。
NEON 和 x86 的常规对照与配对实现见[主机结果](kunpeng.md)。

- [Triton 双 CPU 解释与 910B2 编译](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52474095119)
  逐个检查实际读写地址。每个程序 64 行、每次 128 列，共 20 个 K 片。
  原版投影与激活分别使用 288 个和 144 个逻辑程序，候选为 144 个。
  [适配器输出](evidence/triton/paired.mlir)可见两个 BF16 中间往返、一个最终转换、两个权重视图和一个输出。
  额外的工作区参数没有被引用。这一层还看不到物理溢出或动态工作区。
  [Arm](evidence/triton/aarch64/interpret.json) 和 [x86](evidence/triton/x86_64/interpret.json)
  的解释器都观察到截断。独立投影和配对投影接各自的截断参考时输出相同。
  18432 个投影值中有 8381 个与最近偶数舍入不同，不能将截断与硬件混作同一种计算。
- [TileLang 生成](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52474255817)
  实际得到 [普通](evidence/tile/original.cc)和[配对](evidence/tile/paired.cc)两个 A2 向量核。
  启动块从 144 个降到 72 个，每块两个子核。UB 最大结束偏移从 66944 增至 67712 字节，
  未生成额外 GM 形参。输入 K 片一次加载、两路使用。
  [CPU 回放](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52474884956)
  编译生成函数体并核对 5760 个权重块、所有投影输出和最终激活。
  [Arm](evidence/replay/aarch64/replay.json) 与 [x86](evidence/replay/x86_64/replay.json)
  的最近偶数舍入激活及后续 2560 个输出均与各自参考一致。

| 每个 token 的逻辑字节数 | 独立投影再激活 | 成对行 |
| --- | ---: | ---: |
| 读 X | 1474560 | 737280 |
| 读权重 | 94371840 | 94371840 |
| 中间投影写后重读 | 73728 | 0 |
| 最终激活写回 | 18432 | 18432 |
| 合计 | 95938560 | 95127552 |

表中包含独立激活对投影向量的再读和激活的最终写回。差值 811008 字节，即 792 KiB，
约占该段逻辑搬运的 0.85%。同一个 5 KiB 输入很可能驻留在缓存里。两条编译路径都没有减少
90 MiB 的权重读取。仅凭这些计数，无法认定 AIV 能取代 CANN 的矩阵乘，也不能判断两种 DSL 谁更快。

两架构共用相同的 TileLang 代码与适配器 MLIR。Triton 投影 TTIR 中安装目录不同，
Arm 的原始版本另存于 aarch64 目录。为了保持仓库无行尾空格，
[格式清单](evidence/triton/source-format.json)记录了去除的空格、行号及还原前后的文件哈希。
