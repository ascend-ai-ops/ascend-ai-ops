# 仅跳过零初态的首块乘法

## 入口和契约

从 [历史单写](../README.md) 的 [已生成 A2 内核](../generated/candidate.cc#L67-L80) 继续。
矩阵核每块计算 W × S，结果经 FP16 临时页 workspace_1 交给两个向量子核。
当首块状态全为正零且首块权重有限时，这一乘积为零。向量核可以直接使用 U 生成首块 V，
仍保留 U 从 FP16 到 FP32 再到 FP16 的转换。下一次乘法使用向量核按原公式写出的 S[1]。
V、各块入口状态 S、最终状态 FS 和后续 chunk_o 的读出都是验收对象。

在上一阶段补丁之后应用 [first.patch](first.patch)。新增编译参数 `assume_zero_first` 默认关闭。
本次只有 [生成脚本](emit_first.py) 显式开启，原完整示例仍走历史单写路径。
限制为上一阶段已经接受的 FP16 布局、FP32 累加和 B=1、H=2、L=1024、C=DK=DV=BK=BV=128。
调用方须在选择该变体前确认以下条件。

- S 的第一页与独立临时区初始值为正零，且没有对临时区的外部观察或别名。
- 前 128 行的 W 与 U 都有限且无负零。U 的非零元素为 FP16 正规数。
  这一限制排除了非有限值乘零、零符号和次正规数处理可能引入的差异。
  本路径不读取设备数据来推断这些条件。无法事先保证时沿用原模式。

## 同步和验收

矩阵核与向量核都从块 1 开始处理事件 0。首块不读 S、W，不执行第一组矩阵乘，
不写或读 workspace_1，也不执行配套的 MTE2 到向量流水线同步、转型和减法。
事件 1、2、3 与其余块保持原顺序。这里仅消除已知零值的首块周转。
[普通跨核复制仍经 GM](https://github.com/tile-ai/tilelang-ascend/blob/d1c87a487f6075b1299dcbc7c4864b23ef76630e/src/transform/ascend_workspace_reduction.cc#L534-L539)。

在 GitHub 托管 AArch64 和 x86-64 CPU 运行 `python gdn/history/first/emit_first.py results`。
脚本校验上游原件、第一阶段补丁和已归档的单写 TIR 与 AscendC，仅生成 first.cc、first.tir、
first.json。核体范围为从设备函数声明至 tiling 函数前，摘要和边界随记录保存。

两头、每头八块，预期两次 128³ 矩阵乘消失，跨核会合从 64 降至 62。S、W 各少读 64 KiB，
workspace_1 少写和少读各 64 KiB，总计减少 256 KiB 逻辑 GM 搬运。S 的读取总量应为
458752 字节。其他历史页写入不变。后续 CPU 回放需逐块检查搬运和事件，四组业务张量
应与本架构单写基线逐位相同。仅编译或同步回放无法确认设备时序、数值模式和延迟收益。

上游示例及其生成源码保留 [Tile-AI MIT 许可](../../LICENSE.tilelang)。

## 使用生成内核核实

[基线计数](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52471951374)和
[首块回放](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52471951404)来自同一提交。
[矩阵核](evidence/first.cc)与两个向量线程执行真实的生成函数体，
每次搬运均检查所在头、块、半页、读写方向和事件阶段。
[Arm](evidence/aarch64/checked.json) 和 [x86](evidence/x86_64/checked.json)
分别与本机单写版本四个输出摘要一致，在 S[0]、W 和 U 满足上文约束时得到下表。

| 两头共 16 个块 | 原始 | 历史单写 | 单写并跳过首块乘法 |
| --- | ---: | ---: | ---: |
| W × S 次数 | 16 | 16 | 14 |
| 跨核同步点 | 64 | 64 | 62 |
| 读取 S 或临时状态 | 512 KiB | 512 KiB | 448 KiB |
| 读取 W | 512 KiB | 512 KiB | 448 KiB |
| workspace_1 读写合计 | 1024 KiB | 1024 KiB | 896 KiB |
| workspace_3 写回 | 448 KiB | 0 | 0 |
| S 与 FS 写回 | 512 KiB | 512 KiB | 512 KiB |

两项合计少搬运 704 KiB。这里只列相关操作，不能按表中比例推算整核提速。
如果上游不能保证首块值域，仍可只用单写版本。该工作负载为 1024 token，
与线上短提示的形状不同。

### 跨机器读出差异

首次归档比较中，Xeon 8573C 与 AMD EPYC 的历史页、V 和 FS 哈希相同，
但使用 PyTorch 半精度矩阵乘法的下游读出哈希不同。不能用另一台机器的浮点哈希单独裁决。
[同一进程内的对照](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52472404318)
复用已生成的两版 A2 源码，分别在 [Neoverse-N2](paired/aarch64/checked.json) 和
[EPYC 7763](paired/x86_64/checked.json) 执行，两版的全部四个输出均逐位一致。
此后以同一进程消费两份生成代码的配对结果为准，记录跨机器读出摘要而不强求其一致。
