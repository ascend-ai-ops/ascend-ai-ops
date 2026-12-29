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
