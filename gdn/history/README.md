# TileLang A2 多块 GDN 状态单写

## 业务入口与交接

固定 TileLang-Ascend 的 [完整示例](https://github.com/tile-ai/tilelang-ascend/blob/d1c87a487f6075b1299dcbc7c4864b23ef76630e/examples/linear_attention_and_rnn/opt_gdn_full.py#L42-L81)。
第 5 个内核 [chunk_h_ker](https://github.com/tile-ai/tilelang-ascend/blob/d1c87a487f6075b1299dcbc7c4864b23ef76630e/examples/linear_attention_and_rnn/opt_gdn/opt_gdn_chunk_h.py#L67-L81)
接收 K、W、U、累计门控和两块独立的零初始化存储。它输出更新后的 V、各块入口状态 S 和最终状态 FS。
第 6 个内核 [chunk_o_ker](https://github.com/tile-ai/tilelang-ascend/blob/d1c87a487f6075b1299dcbc7c4864b23ef76630e/examples/linear_attention_and_rnn/opt_gdn/opt_gdn_chunk_o.py#L71-L75)
读取 V 与 S 得到输出。这里 S 的两个末维为键、值，不能直接按其他后端的值、键布局解释。

每个非末块的两个向量子核分别把同一份转换后的 FP16 半页写入 workspace_3 和 S 的下一页。
候选在编译期让矩阵核读取当前 S 页，删去临时页写回。第 0 页与原临时区初态相同。
之后每一页都来自前一块的同一份 FP16 数据，MTE3 的跨核事件 3 和矩阵核对应等待均保留。
UB 中的 FP32 状态更新、所有转换、末块 FS 和外部参数顺序不变。为保持调用约定，保留原临时区分配。

## 限定与验收

- 只有完整示例显式传入 `single_history=True`。调用方保证两块存储不别名，S 连续，
  S 首块与临时区全零，临时区不会作为结果读回。默认关闭。限定 FP16 输入、float 累加、
  DK、DV、C、BK、BV 均为 128，至少两个完整块。其他形状走原路径。
- 仅在 GitHub 托管 AArch64 和 x86-64 CPU 运行 `python gdn/history/emit.py results`。
  脚本下载并核对原始字节摘要，在临时目录将两份上游 CRLF 文件规范为 LF，再用
  `git apply --unidiff-zero` 应用锁定行号的补丁。只从完整示例解析配置和调用参数，
  绕开 JIT 的设备编译步骤，用 TileLang 生成两版 A2 的低层 TIR 和 AscendC，并记录摘要。
- 上游样例 B=1、H=2、L=1024，共 8 块。每个头每个非末块应少写 128×128×2 字节。
  预期总计减少 28 次 16 KiB 的逻辑半页写入，即 448 KiB。矩阵核仍需每块读取一个状态页。
  需要核对初始页、每次写入覆盖范围、跨核事件、V、S、FS 以及后续读出。源码生成只能证明
  读写位置发生变化，不能单独证明数值正确或性能提升。单块请求没有这项节省。
- 在设备验证阶段仍需检查事件可见性、工作区布局和缓存局部性。读取不同历史页可能比反复读取
  同一临时区更慢。此优化只针对 TileLang 示例，不能据此推断 vLLM 的 FLA 路径收益。

补丁及生成代码沿用上游 [Tile-AI MIT 许可](../LICENSE.tilelang)。

## 已验证的写入变化

[两端代码生成](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52469417677)
得到逐字节相同的 TIR 与 AscendC。[原始](generated/original.cc)与[单写](generated/candidate.cc)内核
只有矩阵核读取的地址以及向量核的临时写回不同。两份源文件按 [生成记录](generated/index.json) 锁定。

[消费者回放](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52470623336)
在 [Arm](evidence/aarch64/replay.json) 和 [x86](evidence/x86_64/replay.json) 编译以上原始函数体。
每头一个矩阵线程和两个向量线程，按实际指针、指令长度和事件顺序检查两半页的生产与消费。
输入为确定性合成的 FP16 Q/K/W/U 与 FP32 累计门控，不含上游投影。
调用上游 ref_chunk_h 作数值参考，ref_chunk_o 消费两版状态及 V，仅将参考函数的分配留在 CPU。

| 2 头 × 8 块，状态相关逻辑搬运 | 原版 | 单写 |
| --- | ---: | ---: |
| 临时状态写 | 448 KiB | 0 |
| 历史页与最终状态写 | 512 KiB | 512 KiB |
| 矩阵核读入状态 | 512 KiB | 512 KiB |
| 已完成的跨核同步点 | 64 | 64 |

同架构两版 S、V、FS 及读出逐位一致。Arm 回放对上游参考的最大绝对误差分别为
1.53e-5、6.11e-5、1.53e-5、7.63e-6 以内，x86 对参考均为零。跨架构不要求浮点哈希相同。
本次只减少指定状态写回，保留其他三个工作区和临时页分配。CPU 的三方会合强于设备异步通知。
上机先核对第 0 页、每块交接的可见性和最终输出，再比较 MTE3 写事务、缓存命中、等待周期和总时延。
只有确认实际负载走这个多块内核，才有理由把它排进租卡验证。
