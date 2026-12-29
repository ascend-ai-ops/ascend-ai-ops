# 为单行 UPDATE 保留 512 列的编译期槽距

从[单行分块](../README.md)继续。固定 FLA 的[主机选择器](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_host/causal_conv1d_tiling_planner.h#L44-L53)
给 512 列分配了能覆盖它的最小档位 4096。Arch22 每任务使用五个 BF16 输入槽、
两个 BF16 输出槽和八个 FP32 计算槽，原版三个 InitBuffer 共申请
`(5×2 + 2×2 + 8×4)×4096 = 188416` 字节。512 列都能装入 23552 B。
固定入口只为这一次真实形状实例化私有模板。保留 CANN 主机枚举、序列化结构与 tiling key。
权重、历史和工作区仍各自独立，原位复用仅在已有事件后发生。UB 行间隙从 224 块改为零，
GM 间隙仍为 480 块。保持 16 个任务、宽度四的卷积和后续 15 步反馈。

按顺序应用 [ring.patch](../../ring.patch)、[rows.patch](../rows.patch) 和 [tile.patch](tile.patch)。
在专用 910B2 构建同时打开先前两项和 `FLA_GDN_A2_COMPACT_UPDATE=1`。
未核实实际调度、安装版本、卡型及同步语义前保持原始构建。沿用[许可和归属](../../handoff.md)。

GitHub CPU 分别编译原版和特化，核对模板条件、真实申请字节、槽位首尾地址和逐行搬运。
必须复现同机的 16 步输入、物理页、卷积历史、读出和投影，不能增加 GM 访问或漏读任何通道。
CPU 实验以实际请求条件选定模板后直接观察 Init 和 Process，设备入口与 CANN 注册未上机。
设备需额外核对专用模板的代码体积和分支代价，申请量下降不意味着并发或吞吐上升。

## 结果

[GitHub 52493757969](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52493757969)
在 [Neoverse-N2](evidence/aarch64/compact.json) 和 [Xeon 6975P-C](evidence/x86_64/compact.json)
上逐任务核对了真实选择条件和三次申请。槽距 4096 变成 512，输入、输出、计算区分别
申请 5120、2048、16384 B。合计每任务 23552 B，较初版少 164864 B。
共享的主机 tiling 数据结构和键值保持不变。每步仍有 16 个通道任务、48 次读调用、
32 次写调用和 96 对事件。每端 16 步的两版结果逐项相同。
相比上一轮，Arm 复现全部摘要，x86 换机后仅三个投影摘要不同，反馈仍相同。

这是 CPU 事件模型拦截的 AscendC 申请参数，不能替代设备编译和运行。
模型为读取真实的事件编号，在检查选择器后派生相应模板并调用其 Init 和 Process。
若设备编译器保留两条路径的最大预留，必须按设备结果重新判断收益。
不同于 [TileLang 归一化](../../../../norm/tile/scratch/README.md)，此处缩小了申请参数。
