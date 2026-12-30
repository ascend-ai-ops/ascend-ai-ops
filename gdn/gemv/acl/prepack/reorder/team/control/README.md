# 非 ACL 机器的正常回退

[首轮 x86 记录](../evidence/x86_64/original.txt)显示，EPYC 7763 的原版 oneDNN
无法创建该 BF16 矩阵乘描述符，固定版 vLLM 因而保留权重并分派 torch 线性层。
基线与候选的[目标文件](../evidence/x86_64/pair.json)和[两个动态库](../evidence/x86_64/ops.json)
在这一架构逐字节相同。旧的校验器却强制所有 CPU 都必须完成打包，
导致 [52672159040](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52672159040)
的 x86 作业在第一次权重装载时停止。该轮 Arm 验证和计时已完成。

在相同的上游分派点允许真实回退，保留 Arm 的强制校验。在两个版本的每层投影出口观察
形状、输入、输出摘要和权重是否仍在。核对实际调用原生算子的次数。仅重跑 x86，固定
oneDNN 上限为 AVX2 以覆盖不支持该 BF16 primitive 的路径。无论宿主型号，均不采信耗时。
保留每个进程的日志。原版和候选必须都回退、扩展字节相同、十二次投影逐项相同。

[修复后的 x86 作业](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52675045522)
在[受限 AVX2 的 Xeon 6975P-C](evidence/x86_64/runner.txt)通过。
[回执](evidence/x86_64/control.json)确认扩展文件一致、两路 12 次投影相同、原生 oneDNN 调用为 0。
该组只验收回退，不代表 x86 原生 BF16 性能。
