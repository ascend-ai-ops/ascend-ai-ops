# 鲲鹏主机侧的请求长度快照

入口是 vLLM-Ascend [`NPUModelRunner._prepare_inputs_impl`](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_runner.py#L1099-L1144)。调度器提供请求顺序、状态池行号和本步 token 数。主机先把计数按批次顺序取出，生成注意力状态判定用的长度，再将原始计数快照和含图填充的上界交给 [`AscendInputBatch`](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_runner.py#L1297-L1356)。本候选合并同一步中的两次取数和加法。CPU 交付物是实际注意力状态、批次快照和下一步仍可用的请求计数。设备位置、slot 映射及模型输出要在后续 NPU 阶段验证。

**最低验收条件**是同一批次经原版和补丁版后，注意力状态、请求顺序、三个长度相关字段的值、类型及填充完全一致。对重复行号保留每次出现的位置，后一步换序并覆写工作区后，前一步的两个私有快照仍需保持原值。验证必须确认普通路径命中原生扩展，保守路径实际走回原实现。GitHub 托管 Arm 和 x86 各自对比基线，计入 Python 边界、分配、快照和消费成本。只据此判断主机侧候选，不能用 FP64 回放时间推算模型收益。

## 现有证据与适用范围

历史 Qwen3.5-4B 的 120 步同步 decode 中，鲲鹏 920 的输入准备和注意力元数据合计每步 3.977 ms 线程 CPU，占 9.16 ms 的约 43%。旧版本的两个阶段包含许多其他工作。此数据仅说明检查方向，不代表当前取数的耗时或可节省量。GitHub Arm 是代理机，无法验证鲲鹏 920 的实际收益。

* Ascend 基线固定为 `5275f4bf77327d27259ec55a613039cce1b95772`。[原始计数更新](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_runner.py#L1706-L1734)和[上界生成](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_runner.py#L1297-L1306)在普通同步批次使用同一个计数池、索引和调度量。
* 数据生产者另查 vLLM [批次组装](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/model_runner.py#L1510-L1521)及[状态池](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/states.py#L65)。索引为 `np.intp`，在 64 位主机通常是 64 位。调度量及计数为 `np.int32`。这份 vLLM 源码只用于核对接口，运行时仍按实际数组检查。
* [`build_attn_state`](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/attn_utils.py#L568-L598)先读活跃行。在 [Mamba 混合模型](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_states/mamba_hybrid.py#L656-L686)上，传给注意力元数据的也是工作区 `seq_lens_np`。[元数据构造器](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/attn_utils.py#L290-L304)会将这一视图作为缺省上界。批次对象另外保存的独立上界不能与工作区共用存储。
* 仅在同步、单个流水线阶段、无上下文并行、无草稿和自适应验证的普通批次使用扩展。受保护路径保留真实 D2H 事件与修正、[PCP 对本地快照的改写](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/pcp_manager.py#L429-L446)和 [FIA 边界计算](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_runner.py#L1736-L1789)。FIA 最终行数改变时，第二段沿用原始逻辑重新生成快照。普通路径两段之间由设备计算精确位置，主机上界不能替代这些位置。

## 接口与构建

[`lengths.patch`](lengths.patch) 从 vLLM-Ascend 仓库根应用。[`lengths.cc`](lengths.cc) 独立编译为可导入的 `_gdn_lengths`。用同一 Python 环境的 CPython 与 NumPy 头文件，在 GitHub Linux CPU 上构建。AArch64 沿用 Armv8.2-A 和 TSV110 调优，x86 使用同一源文件。按请求编号访问的计数可能不连续，不假设 SIMD 加速。

```sh
arch_flags=
if [ "$(uname -m)" = aarch64 ]; then
    arch_flags="-march=armv8.2-a -mtune=tsv110"
fi
g++ -std=c++17 -O3 -fPIC -shared $arch_flags $(python3-config --includes) \
    -I"$(python3 -c 'import numpy; print(numpy.get_include())')" \
    lengths.cc -o "_gdn_lengths$(python3-config --extension-suffix)"
```

`_gdn_lengths.pack(counts, indices, scheduled, seq_lens_np, n, padded)` 接受本机字节序、对齐、连续的一维 NumPy 数组。索引支持 `intp` 或 `int32`，其余数组为 `int32`。返回独立的 `(num_computed_tokens_np, upper_bound_np)`，长度分别为 `n` 和 `padded`，上界尾部为零。原生函数只更新工作区前 `n` 行，工作区尾部由上游在原位置清零。输入不匹配、负索引、越界、计数无效、加法溢出或工作区与输入重叠时返回 `None`，不改写工作区。调用期间保留 GIL，没有全局数据缓冲或跨调用裸指针。状态池与批次在同步输入准备期间由当前 runner 独占，外部线程并发修改这些数组不在适用范围内。

## 双 CPU 结果

[52470483270](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52470483270)
编译 CPython 原生扩展后，执行固定版本的整个输入准备函数、注意力状态判定与真实 Ascend 输入类。
预填充、位置计算、采样 token 合并均使用 vLLM Triton 内核的 CPU 解释器。
图模式先把长度 64 和 17 的请求补一个占位行，随后换序解码并补到 4 行，再切换异步调度标志触发回退。
三次上界分别为 `[64,17,0]`、`[18,65,0,0]`、`[66,19,0,0]`，两端相同。覆写工作区后仍能读旧快照。

| GitHub 机器 | 原版中位数 | 合并后中位数 | 配对节省中位数 | 更快组数 |
| --- | ---: | ---: | ---: | ---: |
| [Neoverse-N2](evidence/aarch64/lengths.json) | 105.61 μs | 101.26 μs | 4.37 μs，4.13% | 21/21 |
| [Xeon 6975P-C](evidence/x86_64/lengths.json) | 48.08 μs | 45.99 μs | 2.17 μs，4.51% | 21/21 |

计时在正确性通过后执行。每组每版运行 400 次两请求补到四行的同步解码，交替先后顺序，
按同组差值取中位数。包含分配、Python 到 C++、CPU 内存复制、图填充及批次构造。
计时段移除设备内核提交，复制采用 CPU 张量，旋转位置编码更新和分布式回调为空。
这里测得线程 CPU 时间，未覆盖完整引擎、设备、真实鲲鹏或客户请求的端到端延迟。
首次版本的异步回退只覆盖开关条件，不模拟并发的 D2H 生命周期。
