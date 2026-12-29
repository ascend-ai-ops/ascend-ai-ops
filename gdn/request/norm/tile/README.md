# 从 GDN 递推读出到门控 RMSNorm

## 入口和交接

在 GitHub 两种 CPU 架构上沿用 [A2 离线生成环境](../../../../.github/workflows/gdn-gemv-tile.yml)，
执行 `python gdn/request/norm/tile/emit_norm.py results`。
[生成器](emit_norm.py) 将 [内核](kernel.py) 的两种固定形状降到 A2 TIR 和 AscendC，
分别写出 `prefill.tir`、`prefill.cc`、`decode.tir`、`decode.cc`。
`tile.json` 记录编译环境、源码摘要、启动数、复制位置和 UB 布局。
只选择 NPU 存储规划，禁用设备二进制编译和主机代码生成。

面向 [Ascend GDN 的非散射输出分支](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L1402-L1426)。
调用方必须显式提供四个 BF16 张量，顺序是 `x, z, weight, out`。
`x` 为连续的递推读出，`z` 为原始打包投影末段，`weight` 为连续的 128 项共享权重。
`out` 为调用方已有的连续有效前缀，禁止与输入共用存储。输出沿用该地址，
保持图缓冲尾部不变，并可直接展平为 `[T,4096]` 交给输出投影。

| 入口 | T | x、z、out 形状 | z 两个 token 之间的元素数 | 自 z 起始地址覆盖的视图 |
| --- | ---: | --- | ---: | --- |
| prefill | 64 | [64,32,128] | 12288 | [6080,128] |
| decode | 1 | [1,32,128] | 按 4096 处理 | [32,128] |

[上游准备函数](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/ops/triton/fla/fused_gdn_prepare.py#L260-L270)
保留了投影的 token 步长。`arguments` 只创建视图，保持四个起始地址。
每个逻辑块处理一个 token，两路向量任务各处理连续 16 个头，
从 z 首元素开始，按 `cid * pitch + vid * 2048` 定位。每次只读 2048 项，
跳过两个 token 之间的 Q/K/V，不需要预先整理 z 或为末尾额外预留空间。

## 计算与验收

对齐 [上游归一化与门控顺序](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/ops/triton/layernorm_gated.py#L92-L124)。
每头求平方和，再乘 1/128，加 1e-6，开方后用 1 除以结果。
x 依次乘倒数、权重和 `z * (1 / (1 + exp(-z)))`。
中间运算全部使用 FP32，写回前仅一次 `CAST_RINT`。每个任务只读一次 x、z、weight，
只向 out 写一次。倒数保留在 UB，适用于
[传入 out 且无需反向的调用方](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/ops/layernorm.py#L173-L197)。

拒绝额外 GM 参数、工作区、读写位置或末次舍入的变化。回放时应核对真实偏移、
逐项输出覆盖、未使用区域和独立数值参考。该生成步骤本身无法证明设备指令选择、
归约顺序、精度或性能。其他形状、门控次序、激活、权重类型、epsilon、可训练路径、
散射输出及不兼容的步长都应沿用原实现。

## 来源与许可

派生自 Tile-AI 的 [RMSNorm](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/examples/normalization/rms_norm.py#L39-L170)
和 [SiLU](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/examples/activation/silu.py#L14-L40)。
这两个文件在锁定提交 `d1c87a48` 与发行标签对应的 `89a9364e` 上 Git 对象一致。
保留 [MIT 声明和许可全文](../../../LICENSE.tilelang)，Copyright (c) Tile-AI.
本实现将 128 列常驻 UB，加入权重、打包 z 的直接读取和门控，并改为写入调用方的输出。
