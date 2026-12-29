# 保留连续 QKV，跳过必被覆盖的输出清零

固定 [Ascend 5275f4bf 预填充入口](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L631-L652)。
单卡 BF16、64 个活跃 token、无填充或检查点、没有编译和捕获时，
[门控归一化](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L1399-L1427)
直接写满独立输出，随后投影覆盖全部 64 行。对照仍用原 Triton 核。
候选让同样的 32 个程序每个复制完整两行 QKV 和 B/A，不给准备内核传递输出地址。
保留 Z 的行距和 8192 列连续 QKV，不要求更新 FLA。预期少 524288 B 的逻辑写，
输出分配和 QKV 复制量不变，不能据此推断实际时延。

在干净插件源码根应用 [dense.patch](dense.patch)。只在导入前显式设置
`VLLM_ASCEND_GDN_DENSE_PREFILL=1` 时可用，与 [view](../README.md) 互斥。
没有有效元数据、图捕获、编译、混批、非固定形状或投机解码仍走原路。
任何可能让核心算子提前返回或不完整写回的新分支都须重新核实。原版和候选使用相同 CPU
卷积、递推、归一化和输出投影，在候选目的区填 NaN，必须逐位比对所有预填充输出及后继状态。
另核对 910B2 适配器中没有输出清零、掩码或额外输入。沿用 [Apache-2.0](../../../LICENSE.vllm)。

## 结果

[GitHub 52491112593](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52491112593)
在 [Neoverse-N2](evidence/aarch64/dense.json) 和 [EPYC 7763](evidence/x86_64/dense.json)
分别给全部 262144 项 BF16 输出填入 NaN，再验证真实归一化和输出投影。
每端的原版与候选在预填充及第一步解码的全量摘要相同，反馈分别为 1991、989。
模拟捕获期间回退到清零版。两端编出的 [910B2 适配器](evidence/candidate.mlir)
字节相同。与[原版记录](../ir/aarch64/lower.json)比较，输入保持两个，
准备内核只输出 QKV、B、A，TTIR 的写入站点由四处变为三处，掩码访问从七处变为零。
输出内存仍须分配，准备时少写 512 KiB。独立于改行距的方案，不能叠加两者的数据量。
尚未在真实设备上检查是否存在内核预热开销或其他写入。
