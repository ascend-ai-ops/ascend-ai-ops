# 每行只展开一个 FP32 块的门控 RMSNorm

## 入口与交接

基线是[已归档的权重复用版](../repeat/README.md)，其中
[归一化倒数](../repeat/evidence/prefill.cc#L74-L84)仍从 16 项广播为 2048 项。
在 GitHub 的 A2 生成环境运行 `python gdn/request/norm/tile/compact/emit.py results`。
[生成器](emit.py)复用上一步的临时源码准备和 UB 解析，先核对权重复用版的源码与归档摘要，
再给同一份临时源码应用[第二个补丁](kernel.patch)。
在 UB 规划前将 `factors` 改为 `[16,8]`。通过一次
[T._src_code](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/tilelang/language/ascend.py#L565-L579)
顺序传入[倒数乘法](row.inc)和[原权重乘法](../repeat/weight.inc)，保留四个 UB 访问描述。
两份 AscendC 和 TIR 都直接取自 TileLang。清单 `tile.json` 的 `kernel_sha256` 仍绑定
[原始视图构造器](../kernel.py)，`baseline_sha256` 绑定对应的 repeat 核体。

预填充 64 个 token，解码每步 1 个。参数顺序仍为 BF16 X、打包 Z 末段、权重、调用者输出。
各子块处理 16 个 128 列的头。归约、FP32 除法、门控、最终 BF16 舍入与写回均保持原顺序。
每个 token 的 4096 项交给原输出投影和反馈选择。

## 向量地址与同步

固定版 TileLang 的 [C++ 封装](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/tl_templates/ascend/common.h#L1482-L1503)
使用 `AscendC::Brcb<T>`、8 位重复次数和两个 16 位目标步长。
本例直接调用该 AscendC 接口，避开同版[标明尚未实现的普通 Python 入口](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/tilelang/language/ascend_tile.py#L884-L909)。
另有[按 256 B 行窗口实现的实验接口](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/tilelang/language/ascend_tile.py#L2749-L2765)。
本例的 512 B 行划成两个窗口，共用一次展开。

[arch22 的 FP32 Brcb 调用](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/csrc/attention/attn_res_fwd/op_kernel/arch22/reduce_common.h#L260-L274)
每次重复读取连续 8 项，写出 8 个 32 B 块。重复 2 次，块步长 1、重复步长 8。
第 r 行的 `inv[r]` 占用 `factors[8*r:8*r+8]`。先以 `PIPE_V` 等待除法完成，
再在 Brcb 和读取这些块的 Mul 之间插入 `PIPE_V`。
[同轴乘法示例](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/csrc/moe/hc_pre/op_kernel/hc_pre_base.h#L111-L160)
中第二输入块步长为 0，重复步长为 1。两个 Mul 的 X 起点分别为 0 和 64，
第二输入均从第 0 块开始。各自重复 16 行，X 与目标重复步长为 16 个块。
两个区间没有交集。沿用权重片段开头的 `PIPE_V`，等待这两次原位乘法完成。

## 最小验收与否决

相对 repeat，每任务倒数展开的逻辑写入从 8192 B 降至 512 B，预期 UB 最高使用字节
从 74688 降到 67008，管线预留仍为 196352 B。两种形状均须保留原 GM 访存、同步和启动参数。
逐条核对归约和门控之间的操作与 UB 地址，拒绝符号、范围、屏障或参数不符的内联代码。
GitHub 两种 CPU 应各自回放同一批 79 个读出，核对各块地址、覆盖、哨兵、
完整 BF16 输出、投影和 16 个反馈通道。任一项不同就拒绝替换。
CPU 生成不调用设备编译器。静态接口依据和回放不能证明目标 CANN 编译、片上资源占用或时延。

继承[Tile-AI MIT 许可](../../../../LICENSE.tilelang)，Copyright (c) Tile-AI。
Ascend 接口和硬件步长按上述公开源码单独核对。

## 结果

[GitHub 52488695567](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52488695567)
生成了[预填充](evidence/prefill.cc)和[解码](evidence/decode.cc)两份 A2 核体。
[Arm](evidence/aarch64/compact.json) 与 [x86](evidence/x86_64/compact.json)
各自的 323584 项 BF16 输出、投影和反馈全部通过同机逐位比较。

| 79 行合计 | 初版 | 重复权重 | 再压缩倒数 |
| --- | ---: | ---: | ---: |
| 每任务 UB 最高使用字节 | 82880 | 74688 | 67008 |
| 普通 Broadcast 调用 | 316 | 158 | 0 |
| Brcb 调用 | 0 | 0 | 158 |
| 相对初版少写的 UB 展开字节 | 0 | 1294336 | 2507776 |

每任务的使用范围比初版少 15872 B。相对权重复用版再减少 1213440 B 的逻辑展开写入。
仍有 316 次事件设置和 2370 次屏障。权重读取 40448 B，全局读写和
`InitBuffer` 的 196352 B 预留均未下降。无法由此推断能同时驻留更多任务。
