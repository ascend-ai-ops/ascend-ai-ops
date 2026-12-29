# 解码环缓冲的多行搬运

以[同步合并](../handoff.md)的同一份 UPDATE 为入口。固定宽度四、8192 列、每次 512 列、
BF16、无偏置、非推测的单请求单行、连续的状态行和 4096 项的槽间隔。不改变 tiling、
计算或调用 ABI。沿用[上游的多行读](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d.h#L732-L747)
和[反向多行写](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d.h#L828-L842)
的 32 字节步长单位。每行有效 32 块，GM 间隙 480 块，UB 间隙 224 块。
权重一次读四行，历史一次读三行，输入写入槽 3。当前窗口无环绕，
把槽 1、2、3 一次写回同一物理页。保留输入、输出和任务末尾等待。

按顺序应用 [ring.patch](../ring.patch) 和 [rows.patch](rows.patch)。
第二项仅在定义 `FLA_GDN_A2_RING_ROWS=1` 时启用，与事件合并宏分开。
限定范围以外逐行搬运。两宏均只允许用于单独核对过的 910B2 构建。

验收时对 15 个解码步骤分别检查三种多行参数。按描述符计算每行真实源地址和目的地址，
复用原有队列与环槽检查，核对未选页、历史、读出和投影反馈。
每通道块应将读调用从 8 降到 3，写从 4 降到 2。任何逻辑行数、字节数或输出变化都否决。
这是源代码层的调用数，设备端是否拆分须在最终编译产物中检查。沿用上一级 BSD 3-Clause 声明。
