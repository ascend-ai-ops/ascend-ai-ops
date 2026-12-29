# QKV 卷积与后继单行的 CPU 语义回放

## 入口与验收

`fn = conv.build(tmp)` 在临时目录构建 [C++20 回放器](conv.cc)。
[调用接口](conv.py) 为 `y, counters = fn(qkv, weight, state)`，只接受 CPU BF16。
调用者分别将同一初态的独立副本交给连续版和视图版，先传 64 行，再用各自更新后的
同一个 state 传一行。单槽初态有效，空历史由调用方传零。

| 张量 | 形状和交接 |
| --- | --- |
| qkv | `[T,8192]`，行距 8192 或 12288，尾轴连续。从当前视图首地址开始读，允许非零存储偏移。 |
| weight | 连续 `[4,8192]`，从最老历史到当前输入，每通道独立。 |
| state | 连续 `[1,3,8192]`，从最老到最新，原址更新为最后三行原始输入。 |
| 预填充 y | 连续 `[64 头,64 token,128]`。索引 `[h,t,i]` 对应 token t 的第 `128*h+i` 通道。 |
| 解码 y | 连续 `[1,8192]`。窗口依次为前一调用的三行历史和当前单行。 |

要求两版输出及历史逐位一致、与独立数值参考相符，且每个输入有效元素恰被当作
当前输入一次，每个输出与状态元素恰写一次。所有跨行地址在读取前核对。
状态写回只在本次覆盖和边界检查通过后执行。调用方需保证独占状态并检查哨兵、
投影内容和后续消费。任一越界、轴序错误、前后状态不一致均否决。

## 只模拟一组切分

取 [FLA 56d1c7c 的宿主切分逻辑](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_host/causal_conv1d_tiling_planner.h#L141-L236)
作为依据。假设向量核数 48，UB 192 KiB，扣除 8 KiB，按
[每通道 46 字节](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d_tiling_data.h#L22-L37)
分成两个 4096 通道块。按 [token 预算](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_host/causal_conv1d_tiling_planner.h#L296-L309)
每块 3 行，共 22 组，最后一组只有 1 行。解码取单行和 512 通道块。
这些为固定的模拟输入，实际运行时可选择不同的核数、UB 容量和切分。

- 每个块的[初始历史](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d_fn_tasks.h#L96-L156)
  来自调用前的三行快照或 X 中前三行。先读首行，再按
  [32 字节块间距](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d.h#L722-L747)
  读取其余两行。每次传输 256 块，连续版跳过 256 块，视图版跳过 512 块。
  行首按 X 的实际存储基址和视图偏移核验，任何区间都不能进入该行 Z。
- [末块不足三行](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d.h#L1045-L1079)，
  按相同行距重读 X 的第 61、62、63 行写回历史。当前输入共 64 行，
  跨块重读历史共 63 行，末尾回读 3 行，三项单列。计数只表示逻辑读取，
  不能当作物理总线流量。末块至少三行时的 UB 直接写回路径不在本切分中。
- 无偏置预填充采用 FP32 滚动部分和，先累加三项历史，再并入当前项，
  对该结果求 SiLU，按最近偶数舍入暂存 BF16，然后用原始输入推进部分和、
  [按头写输出](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d.h#L860-L900)。
  单行按[普通更新分支](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d.h#L482-L566)
  从最老到最新顺序直接累加，保留原始输入更新状态。

这是独立编写的 CPU 语义模型。没有编译或嵌入 FLA 内核，CPU 用 FP32
`s / (1 + exp(-s))` 近似 SiLU。无法证明设备上的指数近似、舍入、地址描述符、
DMA 重叠、隐式连续化或实际性能。部署版本与许可限制见[入口说明](README.md)。
