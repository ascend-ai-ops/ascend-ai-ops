# 64 个预填充读出与一张末态页

## 入口和交接

由 [单请求执行器](../single/run.py) 为对照、候选分别构造
`consumer.Engine(tmp_root, optimized)`。在导入 Triton 前启用 `TRITON_INTERPRET=1`。
每次 `step(g, beta, initial, offset, cache, slot)` 消费真实门控回放产生的
FP32 衰减、BF16 更新系数，以及先前批次交接的 FP32 状态。返回 BF16 读出
`[T,32,128]` 和 FP32 末态 `[32,128,128]`。调用方使用最后一个读出选取通道，
反馈到下一批次，并核对整段读出、输入、物理页、填充与旧快照。完成后读取 `report()`。

固定 [vLLM 前向函数和 Triton 核](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/third_party/flash_linear_attention/ops/fused_recurrent.py#L19-L253)。
保留实际分配、网格、启发式参数、状态索引和内核运算。只接入必要的导入依赖，
按 [上游默认数学函数](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/third_party/flash_linear_attention/ops/op.py#L16-L25)
在解释时解析 `tl.exp` 和 `tl.log`。保留合成的 Q、K、V 取值模式，
用 BF16 输入、核内 L2 归一化和上游默认的 `1/sqrt(128)` 读出缩放。
通道反馈验证数据依赖，不能当作带模型权重的生成结果。

1. 位置 0 输入一张由 gather 得到的稠密初态。前向函数非原地处理 64 个 token。
   原版分配并写出 64 张状态页，调用方取末页交给 scatter。
   [补丁](final.patch) 只在显式 `final_only=True` 时将状态存储移至循环外，
   分配并返回一张末页。所有 token 的读出仍逐个写入。
2. 位置 64 至 78 的每次调用从同一物理槽读入并原地写回一页。原始索引分支使用
   正槽号和真实页步长，保留页间填充。调用方无需再复制状态。

## 适用边界和否决条件

只接受固定的单序列预填充，32 个等宽头，键和值维度均为 128，连续 BF16 Q/K/V、
逐头标量 BF16 beta、FP32 g、连续 FP32 初态，开启核内归一化，前向推理且无人消费
中间状态。显式请求特化但形状、布局或模式不符时拒绝调用。普通调用默认关闭，
保留原接口行为。多序列、变长、原地、推测解码、回滚及前缀检查点均不能套用末态特化。
单 token 解码只走未特化的原地分支。

在 GitHub AArch64 和 x86-64 上分别核对全程同机的原版与候选，要求读出和末态逐位一致。
解释器实际访存需逐程序匹配输入、状态和读出地址，覆盖整个网格，拒绝遗漏、重复和越界。
预填充的状态写入和返回分配应从 128 MiB 降至 2 MiB，共保留 64 个读出。
解码各步状态读写均为 2 MiB。数据量指张量分配与解释器有效地址，不代表设备总线流量。

每版按各自接收到的门控与投影独立推进 FP64 参考，不用上一轮实测页重置参考。
检查每个 token 的读出和每批末态，记录最大绝对误差和相对 L2 误差。
读出的相对容差取两倍 BF16 机器精度，末态取 `(2 × 128 + 16) × 累计 token 数 × FP32 机器精度`。
这两项仅作筛查，不构成误差上界证明。非有限值、超过容差或地址不符都令验收失败。解释器的 BF16
转换行为不能用于证明设备舍入。该路径是受限的上游 Triton 递推候选，
[Ascend 常规预填充](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L1278-L1299)
有独立分派。仍需在真实后端核实可编译性、寄存器与片上存储压力、分派和性能。

## 许可

保留 vLLM 贡献者及 Songlin Yang、Yu Zhang 的原文件声明和
[Apache-2.0 许可](../../LICENSE.vllm)。补丁修改前向分配、参数及末态存储。
原文件另含 flash-linear-attention 的 MIT 许可代码，声明如下。

Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## 双架构消费与编译

[GitHub 52478004299](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52478004299)
在 [Neoverse-V3](evidence/aarch64/recurrent.json) 与 [EPYC 7763](evidence/x86_64/recurrent.json)
实际执行上游的前向函数和 Triton 解释器。每端按相同进程比较旧版与候选，所有输入、
79 个读出、16 个反馈通道和每步物理状态摘要完全相同。解释器逐程序核对读写地址。
预填充非原地状态分配和写入各从 128 MiB 降到 2 MiB，15 步解码两版均写 30 MiB。
原版与候选都需要 128 个预填充逻辑程序。与独立 FP64 参考对照，
所有步骤的最大相对 L2 误差在读出上低于 0.00366，在 FP32 末态上低于 1.26×10⁻⁷。

两架构之间，输入字段与反馈通道都一致，2 次批次读出和全部 16 次物理页摘要不同。
此前的 FP64 代理在第八个读出选中 850，本轮实际 BF16 路径的两版都选中 814。
两次实验的归一化、缩放、精度和消费实现不同，采用同轮原版判断本补丁。

[原版 IR](evidence/all.mlir)和[候选 IR](evidence/final.mlir)的读出写入均留在时间循环内，
候选的状态写入移到循环之后。[两端编译清单](evidence/index.json)中的适配器结果逐字节相同。
架构相关的 TTIR 另保留 x86 副本。[格式清单](evidence/source-format.json)可还原原始空格与哈希。
仅验证到 910B2 的 ttadapter，未运行 CANN。短提示命中的是受限实验入口，
不能把这 126 MiB 计到默认调用的 fla_npu。
