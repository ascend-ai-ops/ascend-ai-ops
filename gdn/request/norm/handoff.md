# 从门控递推读出到输出投影

## 真实入口

[Qwen3.5 选择的 GDN](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/models/qwen3_5.py#L144-L151)
使用[先归一化再门控](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1061-L1075)。
[Ascend 的归一化调用](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L1418-L1426)
把当前有效行写入已有输出。[投影调用](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L729-L748)
展平最后两维并调用单卡 out_proj。

本次明确使用 Q/K 各 16 头，V 和输出各 32 头，每头宽 128，模型宽 2560，BF16，eps=1e-6，
无偏置，SiLU。每对 V 头复用同一个 Q/K 头。此前等头数的末态补丁不适用于这个输入，
两条路径均执行未经修改的上游 Triton 递推。预填充使用稠密初态，解码复用相同的带填充状态页。
Q/K/V 和权重均为合成数据。Z 保持为 [QKVZ 尾部视图](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/ops/triton/fla/fused_gdn_prepare.py#L260-L270)，
偏移 8192 个元素，每 token 跨 12288 个元素，不能把前面的 QKV 当成 Z。单 token 的首维步长不影响取数。

## 交接和否决条件

复用已验证的调度、输入、TileLang 门控与递推消费者。读出 `[T,32,128]` 交给门控 RMSNorm，
在原始输出视图写回，保留未用行及前后哨兵。输出投影在 CPU 上按原单卡调用形状执行
BF16 的 `[T,4096] × [2560,4096]ᵀ`，本轮用投影通道的最大值位置反馈，不能将其解读为词表采样。

- 同一进程内的上游 Triton 归一化与补丁版须逐字节相同，归一化输出、投影结果、物理页和
  全部 16 次反馈均纳入比较。检查内核实际写回和统计缓冲分配，以及 A2 适配器保留的写入。
- TileLang 生成路径独立回放相同张量，按最近偶数舍入检查 FP32 归一化参考及同一输出投影。
  Triton 解释器的截断要独立记录，避免误把 DSL 的差异与算法差异混为一谈。
  对各自舍入参考，逐 token 归一化和投影相对 L2 误差均不得超过 0.01，误差与位差一起报告。
  任何跨实现的反馈差异均不视为可直接替换。
- 无实际设备、采样器或模型权重。只在 GitHub 托管 CPU 进行输入输出与编译验证，
  不据此对两套 DSL 或两种设备排序。
