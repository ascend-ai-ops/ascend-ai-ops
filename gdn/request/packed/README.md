# 把投影视图直接交给 GDN 预填充卷积

## 入口、数据与边界

目标是单卡 Qwen3.5-4B 一次 64 token 预填充，随后每次解码 1 token。
固定 [vllm-ascend 的 GDN 入口](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L631-L652)。
非交错投影输出 BF16 `QKVZ[64,12288]` 和 `BA[64,64]`。
每行依次是 Q 2048、K 2048、V 4096、Z 4096，以及 B 32、A 32。
[原准备内核](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/ops/triton/fla/fused_gdn_prepare.py#L44-L76)
复制 QKV、B、A 并清零 core，Z 已保留视图。候选让卷积直接读取 QKV 视图。
按元素计算，每层预填充减少 1 MiB 临时分配、1 MiB 读取和 1 MiB 写入。
两版都需要一次准备内核调用。实际内存流量、同步与耗时要在设备上确认。

单行解码在上游已绕开该准备内核，走 split、reshape 和
[BA 分半](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1461-L1469)。
单行 B、A 已满足连续布局。CPU 上的视图证据不能排除 NPU 对 split 生成 Slice。
本补丁保留单行路径及其原有输出初始化，也不改
[Qwen4Exp 专用的 packed 路由](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/models/qwen4_exp/model.py#L322-L330)。

## 版本前提与回退

**默认关闭。** [固定镜像](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/Dockerfile#L96-L107)
使用 `flash-linear-attention-npu-a2==26.11.0.dev20261210`，早于
[FLA 非连续 X 支持合入](https://github.com/flashserve/flash-linear-attention-npu/commit/56d1c7cbdb2813baad733545493803deb24afeca)。
旧版把 X 标为 AutoContiguous，可能把复制推迟到卷积内部。
只有在部署侧核实 FLA 包、实际装载的算子和 CANN 运行时支持下文的步长契约后，
才可在导入插件前设置
`VLLM_ASCEND_GDN_STRIDED_FLA_REV=56d1c7cbdb2813baad733545493803deb24afeca`。
这是显式的部署声明，环境变量本身无法证明机器上加载了哪个二进制。
未声明时不导入或注册新增算子。不能依靠异常重试，卷积可能已改变状态。

使用 TP1、无 PCP、无推测、无检查点、单条纯预填充、有效长度 64、BF16 稠密投影、
16 个 Q/K 头、32 个 V 头、头宽 128、卷积宽 4 且无偏置。图编译、图捕获或回放、
带填充或混合批、训练及不匹配的投影都保留原分支。原 prepare 的签名和预热表不变。

## 下游如何读取视图

1. [V2 元数据](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn_attn_builder.py#L634-L647)
   给卷积传序列边界、缓存索引和初态标记。GDN 第 718、1441、806、840 行
   传递 QKV、裁剪有效前缀并保留非推测输入。无 PCP 与混合拆批时，
   [第 972–985 行](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L972-L985)
   将 `[64,8192]`、步长 `(12288,1)` 的 X 原样传给 `causal_conv1d_fn(head_num=64)`。
   此处的 contiguous 只涉及缓存索引。Z 的步长为 `(12288,128,1)`，偏移为输入偏移加 8192。
   [归一化](../norm/README.md) 在递推后直接读取它。
2. FLA 的 [Python 调用](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py#L1243-L1265)
   与 [C++ 绑定](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/torch_custom/fla_npu/csrc/src/stable_causal_conv1d_common.cpp#L82-L119)
   传入 `tensor(x_meta)`。[ACL 描述符](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/torch_custom/fla_npu/csrc/include/stable/acl_meta.h#L357-L366)
   同时保留步长和存储偏移。X 标为 IgnoreContiguous。
   [主机切分](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_host/causal_conv1d_tiling_validation.h#L337-L356)
   要求尾轴连续、行距至少为 8192 且是 16 的整数倍。若运行时没有传入正确秩的步长，
   该代码会使用 8192，可能静默读到 Z，必须否决部署。
3. FN 模式的二维输入按变长序列处理，宽度 4 对应固定模板。
   [分块任务](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d_fn_tasks.h#L107-L171)
   按 `xTokenStride` 读历史与首行。无偏置和接受 token 数参数时进入 RunSeqFnRolling。
   [成对预取](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d.h#L722-L747)
   的 32 字节块间隙为 `(12288-baseDim)/16`。
   [末块](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d.h#L1045-L1077)
   若至少有三行，直接从 UB 写历史，否则按 X 步长回读。输出为头优先的
   `[64 头,64 token,128]`。解码改走原有的 `causal_conv1d_update`，消费更新后的缓存。

## 验收

在固定插件树应用 `view.patch`，独立导入新增的 `vllm_ascend/ops/triton/fla/gdn_prepare_view.py`。
CPU 回放可用 `torch.ops.vllm.ascend_gdn_prepare_ba_core = mod._prepare_ba_core` 接入真实 Triton。
调用 `mod.fused_gdn_prepare_view(mixed_qkvz, mixed_ba)`，返回顺序与原版一致，为 QKV、Z、B、A、core。
用以下 SHA-256 核对文件。

| 文件 | 摘要 |
|---|---|
| 原始 `attention/gdn.py` | `1eb17a21e46ed74c1dbbd54f5444b3a25131d79deb204b6cb4693e8a680c5caf` |
| 补丁后 `attention/gdn.py` | `266858df2e8cbc0de724050ebb84aaae46b17357e43217f2e97791b979f84841` |
| 新增 `ops/triton/fla/gdn_prepare_view.py` | `b065b3905ce77f467359dd5202ce5f6654941309b75e0e122c20fa92fb9a6dac` |
| 未改动的 `ops/triton/fla/fused_gdn_prepare.py` | `b136398c324fece94919d64873c4741cf1ab67714cbdbc375d91eef5e0b613f2` |

原版与候选都要比较以下交接点。

- QKV/Z 与投影共享存储但互不重叠。用可区别各行的内容验证所有元素和地址。
  B、A、core 各有独立存储，core 全零。自定义算子只接收 BA，绝不返回输入别名。
- 降到 Ascend910B2 后，准备内核无 QKV 参数和写回，BA 顺序、32 个逻辑程序及 core 清零保留。
- 验证卷积输出、末三行状态、后继解码和归一化输出。头数和 token 数同为 64，
  仅比较形状无法发现轴颠倒。任何不符、图路径变化或下游重新物化 QKV 均否决。
  CPU 可核对布局和地址，真实设备上仍须检查部署版本、实际拷贝和端到端耗时。

## 许可

插件补丁保留 [Apache-2.0](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/LICENSE)
与原文件版权。这里只引用 FLA 下游实现。其
[许可说明](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/LICENSE)
区分 BSD 3-Clause 与带 CANN Open Software License 2.0 声明的文件，具体以文件头为准。

## 结果与复现

[首次任务](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52485661071)
中的消费步骤在 [Neoverse-N2](evidence/aarch64/packed.json) 与
[Xeon 6973P-C](evidence/x86_64/packed.json) 均完成。该任务整体失败，独立编译步骤的
补丁应用目录落在仓库下，校验发现文件没有变化。改用临时目录并拆出编译工作流后，
[只重跑 IR](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52486119540) 在两端通过。
原始 CPU 记录来自前一个任务，不能把两个任务混写为一次全绿运行。

[原版准备](ir/original.mlir)与[视图路径](ir/candidate.mlir)均发出 32 个程序，
TTIR 从 3 个读、4 个写、7 个带掩码访存点变成 2 个读、3 个写、0 个带掩码访存点。
准备输出分配从 1581056 字节降至 532480 字节。每次预填充跳过 1048576 字节 QKV
的分配、同量读取和写回。B/A 和 core 的物理输出仍需分配。

[消费者](handoff.md)在两种行距下均读取了相同的 2129920 字节卷积输入，
包含跨块历史及末块回读，读取 Z 的元素为零。卷积与独立参考逐位一致。
每台 CPU 两版的所有交接摘要相同，两步投影的反馈分别为 1991 和 989。
后续替代递推仍有 1 MiB 布局整理，不能当作已经消除。设备上还须证明 FLA 使用了行距，
尤其不能把环境变量、源码版本或此处的 CPU 语义模型视为已加载支持该能力的算子。

分别运行 [消费工作流](../../../.github/workflows/gdn-packed.yml)
和 [IR 工作流](../../../.github/workflows/gdn-packed-ir.yml) 可复现。
