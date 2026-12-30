# 一个活动请求进入两行或四行的解码图

## 入口、交接和最小验收

固定一条普通、无草稿、非 PCP 的 Qwen3.5 解码请求，在位置 127 和 128 让状态跨页。
只给解码图管理器提供四行、两行各自的捕获尺寸，假定捕获完成，让 V2 自己选择描述符。
每个描述符只交给 `prepare_inputs` 和 `prepare_attn` 一次。单行输入核与单行块表融合须回退。
再从混合模型状态入口构造当前批的 Ascend 公共元数据，分别交给开关关闭和开启的 GDN
构造器。检查原始 FIA 边界、裁切后的一行、最终图缓冲和两个消费者取用的视图。
图输入三段数据在两路必须完全相同，地址保持稳定，缩到两行时范围外数据不动。
原版在有填充时增加一次状态填充和一次查询尾部复制，合计 4 次 copy_、1 次 fill_ 和 1 次 sub。
补丁改为一个程序，仍需各自的状态对齐和上游表准备。
用两次实际提交的形参和编译期行数分别生成 910B2 的 TTIR 与适配器。

## 上游与真实入口

固定 [vLLM 82b1863](https://github.com/vllm-project/vllm/tree/82b186332050086d6d5abc711168eef352d83d9a)
和 [vLLM Ascend 5275f4b](https://github.com/vllm-project/vllm-ascend/tree/5275f4bf77327d27259ec55a613039cce1b95772)。
沿用[图构造器锁定清单](../pin.json)、[V2 分派输入](../../../../../single/dispatch.py)
及 [Apache 2.0 许可](../../../../../../LICENSE.vllm)。本层只修改验证入口，不改变[生产补丁](../builder.patch)。

- [生成型混合模型](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/config/model.py#L2650-L2654)
  默认支持前缀缓存。[引擎在未指定参数时采用这个默认值](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/engine/arg_utils.py#L3296-L3333)。[插件](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/utils.py#L1040-L1042)
  据此选择 align。普通 Qwen 层经过[工作进程的后端绑定](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/patch/worker/patch_qwen3_5.py#L438-L469)，
  [设备预填充能力](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn_attn_builder.py#L2037-L2048)
  决定选择 host 或基础构造器。两者都能进入补丁。这里复用上级 host 实例，不探测设备。
  关闭前缀缓存或启用[内部检查点](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn_attn_builder.py#L443-L468)
  时缺少对齐视图。已有的[专用卷积索引融合](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn_attn_builder.py#L1770-L1785)也会优先返回。
- [图配置](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/attention/backends/gdn_attn.py#L277-L306)
  决定构造器是否使用固定地址。只有[本次 FULL 执行](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_states/mamba_hybrid.py#L533-L545)
  才按填充行数构造公共元数据。配置允许 FULL 而运行回落到 NONE 时，也可能准备单行固定地址。
  [实际分派](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/cudagraph_utils.py#L583-L627)
  在单卡已有一行图时优先使用一行。此处的受限捕获尺寸及[跨 DP 同步取最大值](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/dp_utils.py#L186-L210)
  都可能让一个真实请求进入更大的图，本验证只走前者。
- [对齐入口](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_states/mamba_hybrid.py#L593-L606)
  每批用真实设备长度读取批次顺序的工作表，只缓存视图。[运行时传参](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/attn_utils.py#L529-L541)
  会传真实请求数，FULL 捕获走另一支。[布局缓存命中](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn_attn_builder.py#L931-L954)
  要求投机解码。兼容缓存组只由 leader 做完整构造，跟随组会单独重新绑定本组状态号。
- [FIA](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_runner.py#L1752-L1789)
  会产生逐行递增的查询边界。[unpadded](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/utils.py#L539-L589)
  保留整张块表和槽位，只裁切活动长度、查询边界及请求属性。
  [卷积](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L986-L1001)
  读取图行数的状态号和边界，[递推](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L1365-L1384)
  的一维状态切片在本次运行元数据中只取真实 token。长度 [0,1,0,…] 与累计边界 [0,1,1,…] 不可互换。

仅在 GitHub 两种 CPU 上解释 Triton 并离线降级。使用合成调度与已发布的物理页，
省略无关注意力组的构造和状态搬移。未执行模型、ABI、递推算术、CANN 或真实图回放。

[工作流](../../../../../../../.github/workflows/gdn-graph-padding.yml)在每种架构产出
`padding.json`、`lower.json`、`rows2.ttir`、`rows4.ttir` 及对应的 MLIR。
[bridge.py](bridge.py)按固定 Git blob 提取混合状态、AttentionGroup 和公共元数据方法。
组 0 只生产表和槽位，组 1 使用已初始化的静态表指针与真实对齐核。两种构造器开关
各运行一次混合元数据入口，未模拟两次上游请求。每次使用独立的单尺寸分派表与相同的
构造器工作区，仅表示两种可选捕获配置。图已捕获的标志由验证环境设置。

## 双架构回执

[GitHub 52669278741](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52669278741)
双端通过。初始化观察器时显式建立与真实构造器一致的对齐字段，确保 V2 会发现该构造器。
位置 127 的四行图取页 2561，位置 128 的两行图取页 2562。
[原始记录](evidence/index.json)保留所有填充位、上下游视图及两次编译结果。
两种图均保留表准备的通用路径，图元数据构造由六次非空写调用合并到一次提交。
