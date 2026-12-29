# 单请求解码的 Ascend 输入内核

## 形状与提交边界

入口为实际 Ascend V2 的 `prepare_inputs` 及其本地输入准备分支。上游
[位置与序列长度](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/input_batch.py#L397-L452)
分配一个程序处理活跃请求，再用一个程序给未用槽清零，两个循环的步长均为 1024。
[样本与 logits](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/input_batch.py#L455-L554)
再次读取行映射、查询边界和上一个内核写入的长度。两处只有本行依赖。
当图和实际请求都只有一行时，长度尾部也可在同一个程序中初始化。

保留异步行映射复制。仅在原生 FULL 图边界构造成功、容量四、图行数与实际行数均为一、
无草稿且每步采样一个 token 时，单个 Triton 程序负责以下输出。

- 从同一张设备计数表读取精确位置，长度为位置加一。其余三个槽置零。
  读取设备提示长度，仍按原条件决定是否往 input_ids 写入上次采样值。
- 填充设备的完整查询边界 `[0,1,1,1,1,1]`，主机快照独立保留。
  写两项累计 logits 数、零局部位置、零 logits 索引与单项有效性掩码。
- 在原有批次对象、物理页、门控与读出间传递这些字段。沿用上游实际的
  [int64 采样缓冲](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/states.py#L67-L83)
  及 int32 输入。沿用输入缓冲地址，独立分配原本每步新建的三个输出。
  不在 Python 读取设备张量的值，不静态化每步的采样值或状态行号。

## 最小验收与否决

补丁按长度、图边界、单行内核的顺序叠加。最后一步默认关闭。分别在 GitHub AArch64 与 x86-64
运行 64 个提示 token 和 15 次反馈解码。对照已验证的两项主机改动，必须核对全量输出、
设备缓冲尾部、输入生成过程、前一步的私有快照、每步物理页和读出。要求预填充沿用原路，
每步解码只提交一次输入 Triton 内核，保留行映射复制，省去查询边界复制。
记录解释器执行次数和实际的 910B2 适配器 IR，不把 Python 调用次数等同设备任务数。
若产生设备同步、读取 CPU 上界来代替设备位置、改动工作区外内容或数值失配，拒绝替换。
未覆盖的调度形状、提示尾部和不兼容的模型状态都须沿用原路。

## 复现

在本文上一级所列的两项主机补丁之上应用 [single.patch](single.patch)，再将
[single_decode.py](single_decode.py) 放入 Ascend 仓库的 `vllm_ascend/worker/v2/`。
只在显式设置 `VLLM_ASCEND_SINGLE_DECODE=1` 后导入。未设置时不导入专用内核。
沿用上游 Apache-2.0 许可。测试入口见 [工作流](../../../.github/workflows/gdn-single.yml)。
[调度说明](dispatch.md)区分了普通 FULL、仅解码 FULL 和未捕获三种状态。
[run.py](run.py) 对照已装好长度和图边界扩展的两版输入准备。[lower.py](lower.py)
核对解释器实际传入的形状与类型，使用 triton-ascend 3.6.0.post3，选择 9.2.1 编译策略。

## 结果

[GitHub 52477162489](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52477162489)
覆盖 [Neoverse-N2](evidence/aarch64/single.json) 和 [EPYC 9V74](evidence/x86_64/single.json)。
每版 16 次调度均检查了未捕获的回退。模拟捕获成功后，预填充保持 NONE，
15 次解码都由分派器选中 1 行、每请求一个 token 的 FULL 描述符。

| 一次请求的实际调用 | 主机两项改动 | 再加单行内核 |
| --- | ---: | ---: |
| 请求行映射复制 | 16 | 16 |
| 查询边界复制 | 16 | 1 |
| 位置和序列长度 | 16 | 1 |
| 采样 token 和 logits 索引 | 16 | 1 |
| 单行融合内核 | 0 | 15 |

每个架构内，所有输入字段、反馈通道、FP64 读出及物理页哈希逐步相同。
两架构间，输入、通道和物理页相同，16 份 FP64 读出摘要不同。
[TTIR](evidence/single.ttir) 有 4 个读、17 个写入位置，一个条件分支，没有循环。
[适配器](evidence/single.mlir) 把这些标量写降为单元素张量写回。两架构生成的文件相同。
这只能证实接口合并和控制流，尚不能确认过多的小写入是否抵消减少提交的收益。
