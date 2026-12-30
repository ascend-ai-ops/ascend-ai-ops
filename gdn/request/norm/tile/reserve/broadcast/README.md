# A2 门控除法复用已有的 1.0

## 入口、交接和验收

在 [GitHub CPU 工作流](../../../../../../.github/workflows/gdn-ub-broadcast.yml)
执行 `python -u gdn/request/norm/tile/reserve/broadcast/run.py results`。
沿用[真实编译器入口](../native/README.md)、锁定的 A2 模板和归档输入。
传入的 BF16 X、打包 Z、权重、独立输出与原版一致。64 行预填充和 15 步解码
的 79 行结果要经过原有输出投影和通道选择。只接受以下条件同时成立的候选。

1. 编译完整的 `codegen_ascend.cc` 和 `rt_mod_ascend.cc`，用真实 TVM PrimFunc
   生成两个完整 AscendC 单元。逐区间核对 13 块 UB，保留 4096 B 归约工作区。
   只有显式开启并精确命中新布局时才预留 50112 B。旧核保持 58304 B。
2. 仅去掉 `ones` 和一次 2048 元素的填充，门控除法读取原有 `one` 的前 8 项。
   核对所有向量同步、分母和输出地址。158 个任务逐个检查，分子每项复用 256 次，
   分母和目的各 2048 项完整覆盖。每任务省 8192 B 逻辑 UB 写入，全请求 1294336 B。
   GM 流量和 FP32 除法次数不变。
3. 两种 CPU 分别用真实生成核体和模板进行回放。逐位比较同机原版与候选的全部 BF16
   归一化输出、16 次投影和反馈，保留每步摘要。任一偏差均拒绝替换。

## 开启和撤回

在 [reserve 的基线](../README.md) 上增量应用 [后端补丁](codegen.patch)
和[模板补丁](common.patch)。把[核体补丁](kernel.patch)用
`git apply --unidiff-zero` 应用到已有 scratch 改动的独立 `kernel.py` 副本，
保留原核供回退。重新构建后端，并让 `TL_TEMPLATE_PATH` 指向补后源码的 `src`。
仅在选择新核时，在原属性 `tl.gdn_norm_16x128_ub=1` 基础上再以
`fn = fn.with_attr("tl.gdn_norm_16x128_repeat_one", 1)` 标记两个函数。
该属性只控制预留，选择新核才会使用新除法。撤回时必须换回原核、移除新增属性
并清除相关编译缓存。只移除属性会保留新除法且使预留回到 196352 B。

[验证驱动](run.py) 通过单进程的独立编译器插件调用真实后端，生成的旧核必须与
[归档单元](../evidence/generated/) 逐字节一致。候选只允许预留、三个视图及门控
填充与除法段变化。工作流使用 [CPU 回放头](observe.h) 编译完整 AIV 核体和从
补后模板原样取出的两个函数片段。分子来自此前真实执行的 16 项填充。
对于第 `r` 次重复的第 `l` 个通道，分子索引是 `l % 8`，分母和输出索引均为
`64 * r + l`。工作流验证完整 AIV 逻辑、编译器和主机消费者，设备入口的启动语句
只做源码核对。报告和两份生成源码存入各架构的实验产物。

## 设备边界

固定[上游模板](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/tl_templates/ascend/common.h#L701-L718)
已有带连续掩码和重复参数的 `AscendC::Div` 调用。首个源同时使用块步长 0 和重复步长 0
在 A2 上是否受支持仍待验证。CPU 只验证编译器生成的源码、逻辑地址与消费者结果。
没有执行 CANN 设备编译，也不能据此断言物理访存、时延或驻留改善。
沿用 [Tile-AI MIT 许可](../../../../../LICENSE.tilelang)，Copyright (c) Tile-AI。

## 双架构结果

[GitHub 52667163362](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52667163362)
通过。[Arm](evidence/aarch64/broadcast.json) 及 [x86](evidence/x86_64/broadcast.json)
均检查 158 次门控除法，每个分子通道使用 256 次。两份架构的[解码](evidence/generated/decode.cc)
和[预填充](evidence/generated/prefill.cc)生成文件各自逐字相同。单任务申请为 50112 B。
[华为 Div 文档](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta1/API/ascendcopapi/atlasascendc_api_07_0038.html)
列明 A2 和 float，以及双目重复参数接口。
[通用地址重叠规则](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta1/API/ascendcopapi/atlasascendc_api_07_0004.html)
禁止依赖先前迭代已覆盖的输入。这里分子、分母和结果区不重叠。
未找到明确保证该版 A2 Div 同时支持两个源零步长的条款，故保留独立实验档位。
