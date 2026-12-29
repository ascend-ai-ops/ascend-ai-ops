# 同步解码的 FULL 图请求边界

基线是 vLLM-Ascend [`5275f4bf`](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_runner.py#L1174-L1199) 加上[第一阶段补丁](../lengths.patch)。第二阶段只在该版本之上应用 [`graph.patch`](graph.patch)。入口仍是 `NPUModelRunner._prepare_inputs_impl`。它先生成三个长度字段，判定注意力状态，再准备每个请求在拼接 token 流中的起点。这里合并后一步中的前缀和、相邻差检查和填充。输出随原来的 `async_copy_to_gpu` 整块写入同一图缓冲，之后仍按原位置切片，供位置、输入 token 和 logits 索引计算使用。

**最小验收**是先按第一阶段的真实预填充进入解码，核对两版每一步的注意力状态、批次快照、位置、输入 token、logits 索引和填充掩码。解码命中原生入口，预填充和异步步骤不命中。除核对切片后的查询边界，还要比对交接前后全部 `max_num_reqs + 2` 个元素。后一步不得覆盖前一步交还的主机数组。性能比较只测第一阶段和本阶段间的同步 CPU 输入准备差额，保留相同的长度优化。托管 Arm 与 x86 各自配对，不能据此推算鲲鹏 920 或 NPU 的生成时延。

## 等价条件

令活跃请求数为 `n`，捕获图请求数为 `p`，容量为 `m`。只处理第一阶段已命中的同步生成批次。要求运行时 FULL，图描述符明确给出每请求一个 token，图 token 数等于图请求数，`0 < n ≤ p ≤ m`。调度器须标明可用解码图且没有预填充，注意力状态须为 `DecodeOnly`。单 token 提示尾部也可能获准使用解码图，仍走原逻辑。[上游调度器](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/model_runner.py#L1525-L1555)区分这两个标志。

原实现先对全为 1 的调度行做累加，得到 `0…n`，将余下位置填为实际 token 数 `n`。[FIA 图适配](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_runner.py#L1752-L1789)只把 `n+1…p` 这段改成对应位置编号。因此整块内容是前 `p+1` 项为 `0…p`，剩余 `m+1-p` 项都为 **n**。即使 `p=m`，仍有最后一个位置要填。例如两条活跃请求填充至四条、容量为六时，完整数组是 `[0, 1, 2, 3, 4, 2, 2, 2]`，交给批次的切片只有前五项。

[`graph.cc`](graph.cc) 中的 `_gdn_graph.query_start_loc(scheduled, n, p, m)` 逐行核查调度量，接受本机字节序、对齐、连续的一维 `int32` 数组。每次成功都会新建独立的 `int32` 输出，不共享缓存或改变原数组。条件不满足或返回 `None` 时，继续第一阶段的前缀和和 FIA 处理。没有更改 logits 的独立边界数组、设备位置计算或异步复制时序。

在 [第一阶段构建环境](../README.md) 中保留 `_gdn_lengths`，另用相同参数编译 `graph.cc`，输出文件名为 `_gdn_graph$(python3-config --extension-suffix)`。两个扩展均在导入路径时才可能进入第二阶段。

## 对第一阶段的增量验证

[GitHub 52471334842](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52471334842)
使用与第一阶段相同的双请求输入，直接对照合并长度后的版本。额外验证了单 token 提示尾部，
虽然被归为可用解码图，仍从提示缓冲取出 token 1887。四次交接中只有纯同步解码命中，
完整 66 项缓冲和切片、采样位置、长度快照均相同。

| 机器 | 仅长度合并 | 加入图边界优化 | 配对中位节省 | 更快组数 |
| --- | ---: | ---: | ---: | ---: |
| [Neoverse-N2](evidence/aarch64/graph.json) | 105.22 μs | 77.98 μs | 27.34 μs，26.03% | 21/21 |
| [AMD EPYC 7763](evidence/x86_64/graph.json) | 121.78 μs | 85.51 μs | 36.24 μs，29.79% | 21/21 |

每组交错测量每版 400 次 CPU 线程时间。两端均排除设备提交，按组计算差值和百分比再取中位数。
本轮 x86 型号与第一阶段不同，不把两轮百分比相加。未验证实际鲲鹏、NPU 或整机吞吐。
