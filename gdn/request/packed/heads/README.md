# 从卷积的头优先视图直接进入分组递推

## 入口与交接

只改 [投影与卷积回放](../handoff.md) 里的替代 Triton 递推调用。
[Ascend 的切分函数](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L336-L365)
把稠密 BF16 卷积输出 `[64 头,64 token,128]` 分成 Q/K/V 三个视图，再交换头和时间轴。
Q、K 形状为 `[1,64,16,128]`，V 为 `[1,64,32,128]`。后三维的元素步长均为
`(128,8192,1)`。首维长度为 1，寻址无需首维步长。

在 [vLLM 82b18633 的原始前向文件](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/third_party/flash_linear_attention/ops/fused_recurrent.py#L19-L253)
直接应用 [grouped.patch](grouped.patch)。独立使用，不叠加等头数的末态补丁。
`source_heads.module(root)` 返回候选模块，复用 [原始加载器](../../recurrent/consumer.py)。
对照组先将三个视图分别连续化，再走原始非原地前向。
候选调用 `fused_recurrent_gated_delta_rule_fwd` 时保留视图，传入
`grouped_final=True`、`inplace_final_state=False` 和 `use_qk_l2norm_in_kernel=True`。

设 V 头为 h，Q/K 头为 h 整除 2。每个输入指针都已经包含对应头段的存储偏移。
首行相对地址为各自头号乘以 `64 × 128` 再加列号，之后每步前进 128 个 BF16 元素。
原版连续布局每步 Q/K 前进 2048，V 前进 4096。G 和 beta 仍按 token、V 头顺序读取。
读出始终为连续 BF16 `[1,64,32,128]`，交给门控归一化和输出投影。
唯一 FP32 末态页 `[1,32,128,128]` 交回原来的物理槽供后继单行解码。

## 适用条件和否决条件

仅接受一条固定长度 64 的推理序列、上述三种 BF16 视图、连续 FP32 G 和 BF16 beta
各 `[1,64,32]`、同设备的稠密 FP32 初态页。允许非零存储偏移。
显式请求特化且输入不符时在启动前报错。无此参数的普通调用、单行解码、槽位索引、
原地更新等沿用原逻辑。此接口无法获知外部检查点需求，调用方须确认无人消费中间状态。
有检查点、回滚、推测或变长需求时必须使用原版。

- GitHub 两种 CPU 上，在同一进程逐步比较原版与候选。核对每个程序的真实地址，
  64 个读出、末页、未选物理页、归一化、投影和后继解码均须逐位一致。
- 三个输入的连续化临时分配合计应从 1 MiB 到 0。预填充输出状态的分配量和逻辑写入量
  各从 128 MiB 降至 2 MiB。两版均保留 512 KiB 读出和 `(1,4,32)` 网格。
- 用 `python gdn/request/packed/heads/lower_heads.py results` 捕获上游两版的真实签名，
  检查 TTIR 的 Q/K/V 和输出步长，确认 TTIR、910B2 适配器中的读出仍在循环内，
  候选状态写回已移至循环后。输出两版 .ttir、.mlir 及 lower.json。

数据量指张量和有效访问，不能直接换算成设备耗时。
[常规 Ascend 预填充](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L1278-L1299)
存在独立的 FLA 分派。本实验未修改该设备算子，不应计入其性能收益。

## 许可

保留上游文件头、vLLM 贡献者和 Songlin Yang、Yu Zhang 的版权声明。
修改范围为输入寻址、受限前向参数、末态分配和写回。
[Apache-2.0](../../../LICENSE.vllm) 与原文件所含
[flash-linear-attention 的 MIT 声明全文](../../recurrent/README.md#许可) 一同保留。

## 结果

[GitHub 52487776024](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52487776024)
核对了 [Arm](evidence/aarch64/heads.json) 与 [x86](evidence/x86_64/heads.json) 上的
128 个程序。每端同机逐位通过，预填充和下一步反馈分别为 1991 和 989。
跨运行复用上一步的归档时，x86 更换机型后只有预填充投影摘要不同。
消除了进入递推前的 1048576 B 连续化，状态分配和有效写入各从
134217728 B 降到 2097152 B，读出写入保留 524288 B。
卷积之前的视图节省另计，二者作用在不同的缓冲。

[GitHub 52487952827](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52487952827)
在相同调用签名下核对 [TTIR](ir/candidate.ttir) 和
[910B2 适配器](ir/candidate.mlir)。Q/K 的时间步长从 2048 降到 128，
V 从 4096 降到 128，输出仍为 4096。状态只在循环之后写一次。
两端的适配器源码一致，TTIR 分架构归档。[空白还原信息](ir/source-format.json)
保留原始摘要。更长的 15 步反馈见[组合请求](../../system/README.md)。
