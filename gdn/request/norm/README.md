# GDN 读出接带门控 RMSNorm

## 入口与交接

单卡 Qwen3.5-4B 的非交错投影走
[QwenGatedDeltaNetAttention](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1061-L1075)。
Ascend 补丁保留原构造，替换 [forward 和 _forward_core](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/patch/worker/patch_qwen3_5.py#L459-L471)。
[注册表](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/utils.py#L1188-L1192)
把 RMSNormGated 替换为 AscendRMSNormGated。单卡且有 Z 时，
[_forward_core](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L1398-L1426)
将有效读出和 Z 交给 `self.norm.forward_oot(x, z, out=out)`。
结果原址写入 `core_attn_out` 的有效前缀，再按每个 token 4096 个元素交给输出投影。
分布式 scatter、无 Z 分支和输出投影本身不在此次改动范围内。

沿用 [recurrent](../recurrent/README.md) 的 BF16 读出接口 `[T,32,128]`。
按 [端到端交接约定](handoff.md)，本轮两版都运行原始递推，改用 4B 布局的 16 个 Q/K 头、
32 个 V 头，每头 128。Z 取自独立构造的 BF16 投影 `[T,12288]` 的最后 4096 列，
与 [上游 prepare](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/ops/triton/fla/fused_gdn_prepare.py#L260-L270)
一样保留三维视图。T=64 时相邻 token 相距 12288 个元素，T=1 时首维步长无关。
Z 和权重为回放输入，不能据此推断模型文本输出。

## 改动与最小验收

按头用 FP32 计算 `rstd = 1 / sqrt(sum(x*x) / 128 + eps)`，
将 `((x * rstd) * weight) * (z * sigmoid(z))` 转为 BF16。沿用上游乘法顺序。
原版 [LayerNormFn](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/ops/layernorm.py#L173-L191)
给定 out 时不会保存 rstd，但 [Triton 内核](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/ops/triton/layernorm_gated.py#L92-L124)
仍会写出它。候选只去掉这一项分配和写回，保留归一化计算。解码恰有 32 行，
单个程序可完整覆盖，按连续的头寻址，无需有效性掩码或按头数做除余。

| T | 逻辑网格 | 每程序行数 | 省去的 FP32 输出分配与逻辑写入量，各自计 |
|---|---|---|---|
| 1 | 1 × 1 | 64 → 32 | 128 B |
| 64 | 32 × 1 | 64 → 64 | 8192 B |

仅在外层已禁用梯度、有目标缓冲区、X/Z/out 均为同设备 BF16 `[T,32,128]`、
T 为 1 或 64、Z 末两维步长为 `(128,1)`、权重为同设备 BF16 `[128]`、
无偏置和分组、先归一化再做 SiLU 或 Swish 时启用。进入 autograd.Function 前读取梯度模式，
避免把训练误判为推理。其他调用保留原路径，直接调用 `layer_norm_fwd_npu` 仍返回统计量。

在导入 Triton 前设置 `TRITON_INTERPRET=1` 或 `0`。调用 `source.variants(root)`
取得两版 `(obj, mod)`，设置相同的 `obj.weight`，在 `torch.no_grad()` 下执行上述入口。
加载器用 CPU 的最小基类代替 vLLM 注册和设备初始化，直接运行固定版本的 Ascend
构造、forward_oot、LayerNormFn 和内核。回放用 `eps=1e-6`。

任一架构出现有效输出不符、越界、填充被写、回退路径丢失统计量或额外复制 Z，均否决。
核对 Ascend910B2 TTIR 和适配后 IR，确认候选只有 BF16 输出写回，归一化仍在，
解码无掩码或 Z 除余，预填充无额外权重读取且保留跨 token 步长。
这些是静态与 CPU 语义条件。NPU 端仍需检查真实模型的数值、图捕获和设备耗时。

## 来源与许可

`triton.patch` 仅作用于 vllm-project/vllm-ascend 的
`5275f4bf77327d27259ec55a613039cce1b95772`。下载后保留上游文件头、Huawei 与
Tri Dao 的版权说明、FLA 与 Triton 来源以及仓库的
[Apache-2.0 许可](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/LICENSE)。

## 运行结果

[GitHub 52482804792](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52482804792)
执行了[完整交接](handoff.md)。[Neoverse-N2](evidence/aarch64/norm.json) 与
[EPYC 7763](evidence/x86_64/norm.json) 各自的原版和补丁版，全部 79 个 token 的归一化和投影结果、
16 次反馈、输入缓冲与物理状态页逐步一致。移除的 Rstd 是 10112 字节的 FP32 写入和同量分配。
单独调用仍取回 Rstd。两台机器的四份适配器 IR 分别相同，TTIR 保留了不同的工具安装路径。
[空白记录](evidence/source-format.json)用于恢复原始 IR 行尾。

| 910B2 入口 | 行数 | TTIR 带掩码的访存位置 | 整数除法与取余 | 适配器写回位置 |
| --- | ---: | ---: | ---: | ---: |
| [原版解码](evidence/original1.mlir) | 64 | 5 | 1 + 1 | 2 |
| [补丁解码](evidence/candidate1.mlir) | 32 | 0 | 0 + 0 | 1 |
| [原版预填充](evidence/original64.mlir) | 64 | 5 | 1 + 1 | 2 |
| [补丁预填充](evidence/candidate64.mlir) | 64 | 4 | 1 + 1 | 1 |

[TileLang 生成路径](tile/README.md)读取同一机器的原始读出，执行同一份单卡投影。
[Arm](evidence/aarch64/tile-consumer.json) 和 [x86](evidence/x86_64/tile-consumer.json)
各有 15/16 步反馈与本机 Triton 解释器一致，归一化和投影都没有整步逐位相同。
以各自舍入方式的 PyTorch 实现为参考，两架构最大逐 token 相对 L2 误差如下。

| 路径 | 归一化 | 投影 |
| --- | ---: | ---: |
| Triton 解释器 | 0.00001259 | 0.00017921 |
| TileLang C++ 回放 | 0.00009256 | 0.00062749 |

位置 73 的四路选择交叉。Arm 上 Triton 解释器选 1536，TileLang 选 1212。
x86 上 Triton 选 1212，TileLang 选 1536。两端 Triton 的位置 74 输入摘要因此不同。
TileLang 在每步复用本机 Triton 的输入，无独立反馈轨迹。此前的读出、CPU 库和舍入均可能造成差异。
因此不把两条路径视为逐位可替换。上述结果涵盖解释器和生成代码的 CPU 回放，不代表设备舍入或耗时。
