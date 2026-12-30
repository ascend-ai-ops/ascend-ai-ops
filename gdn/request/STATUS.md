# 鲲鹏与昇腾的候选筛选

新增实验只在 GitHub 托管 CPU 上运行。分开评估 Arm CPU 推理和 Ascend 插件。
前者已经在原生 vLLM worker 生成 token。后者使用固定版编译器、真实方法、合成张量和 CPU 消费者，
其中的读出与反馈仍是测试通道。没有运行 NPU、完整 32 层检查点或鲲鹏实机。

## 当前交接

**昇腾先验三组输入，鲲鹏先查布局。** 每项独立回退。只在实际路径命中时进入下一步。
模型来源与分组条件见[规划器说明](system/ring/abi/graph/aligned/groups/plan.md)。
原来的 64 项提示加 15 步解码没有覆盖 128 换页，已用连续两步另外核对跨列状态。
下列量来自不同边界，不能相加。

| 可分开撤回的交付物 | 实际证据 | 仍须核对 |
| --- | --- | --- |
| [Arm CPU 累计补丁与日志检查器](../gemv/acl/prepack/reorder/team/worker/kit/README.md) · [清单](../gemv/acl/prepack/reorder/team/worker/kit/evidence/x86_64/arm.json) | N2 上两层合成权重、三个工作线程、两次真实离线生成。[投影和反馈](../gemv/acl/prepack/reorder/team/worker/README.md)一致。[八对请求](../gemv/acl/prepack/reorder/team/worker/timing/README.md)均更快，配对降幅 16.45% | 鲲鹏进程能否使用 ACL 和 SVE128 并实际切换两种布局。NPU 宿主没有这条推理收益 |
| [V2 三组输入累计包](system/pipeline/groups/README.md) · [清单](system/pipeline/groups/evidence/x86_64/three.json) | 七个插件文件与两个主机扩展源码。24 个 GDN 层各取正确页。[三组主机](system/ring/abi/graph/aligned/groups/host/README.md)对照原版，N2、EPYC 各 8/8 配对节省 8.38%、7.61% | 同步本地准备、三组同规格、单槽单 token、非捕获 FULL。两次热 JIT 提交减至一次，空设备终点不能推断真机时延 |
| [Ascend 单片迁移补丁](system/ring/abi/graph/aligned/groups/consume/migrate/ascend/README.md) · [源码](system/ring/abi/graph/aligned/groups/consume/migrate/ascend/wide.patch) | 页 3、5、7 转到 11、13、17。每个 2 MiB 递推状态从 256 轮降到 64 轮，三层总读写量不变。关闭时 adapter 与原版一致 | 只会影响换页步。单独看 32 KiB 中间区、真实搬运、峰值 UB 和跨页延迟 |
| [TileLang A2 最终源码包](norm/tile/reserve/vector/host/lifetime/kit/README.md) · [清单](norm/tile/reserve/vector/host/lifetime/kit/evidence/x86_64/delivery.json) | 两条白名单 AIV 路径，58,304 B UB，去掉未用的地址查询及 Cube 缓冲。[生成器验收](norm/tile/reserve/vector/host/lifetime/README.md)核对数据操作、事件配对和最后释放 | 真实 SDK 编译、事件和异步写回、发布库与当前流、设备舍入。原[独立反馈](norm/tile/reserve/vector/consumer/README.md)只覆盖数据操作 |
| [FLA 稳定 ABI](system/ring/abi/delivery/README.md) · [独立打包](system/ring/abi/delivery/evidence/index.json) | 双架构历史验证，单台 x86 打包。三个累计档位分别应用、撤回。优先验证 owner | 动态库是否实际加载、图重放是否调用启动器、真实工作区及异步生命周期 |

[四组跨页联通](system/pipeline/groups/live/README.md)已核对真实输入整理、三组迁移、卷积及递推读出的交接。
[捕获准备时保留的元数据](system/pipeline/groups/live/capture/README.md)也已直接驱动跨页消费，
两步均核对 24 层的状态、卷积、查询和长度视图。尚未执行设备捕获。
[跨页输出投影](system/pipeline/groups/live/projection/README.md)已在每种 CPU 上逐位复核六份读出，
包括最终版 TileLang 解码核。**FULL 捕获时仍选原 Triton，回放不会重走选择逻辑。**
图内优先验证[单行 Triton 补丁](system/pipeline/groups/live/projection/full/README.md)。
沿实际图管理器接同步 CPU 终点，三组两步移除 768 B 统计量写回。V3 匹配归档，
Xeon 匹配同机原版，保留两份跨主机投影差异。不要把 CPU 组合回放当成生产命中。
[第一版组合请求](system/README.md)及[流程说明](system/stage.md)保留供追溯。
上述 ZIP 由各目录下的工作流生成，检出源码时不依赖 ZIP 文件。按清单核对 SHA-256。
同机比较每一步，跨架构核对不变量。图捕获、NPU 设备队列和正式模型权重均未运行。

## 续作入口

- [FLA 源码交接](system/ring/delivery/README.md)独立于插件。
  [打包验证](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52498813492)
  在两台主机分别从干净的 FLA 56d1c7cb 恢复四档修改后的完整头文件，核对已有的双架构
  消费记录。下载后两份压缩包逐字节相同，见 [Arm](system/ring/delivery/hybrid-evidence/aarch64/delivery.json)
  和 [x86](system/ring/delivery/hybrid-evidence/x86_64/delivery.json) 清单。包内 events、rows、tile、hybrid
  四份补丁都是**从原版开始的累积补丁**，任选其一。源码目录中的分步补丁则须按顺序应用。
- 三组输入包已含行号、槽位、图输入与对齐收集，勿与旧插件包叠加。
  不同层次和不同基线的节省不能相加。独立的 Arm MLP 仅对 CPU 推理有意义。
- [V2 物理页距追踪](system/ring/layout.md)确认两条 Mamba 分配路径都可共用物理槽。
  卷积历史和递推状态同槽时，即使无填充，卷积视图的页距也超过 24576 个 BF16 元素。
  若该步长保留到 FLA，紧凑页专用的 rows、tile 都会回退。
  [混合页候选](system/ring/rows/tile/hybrid/README.md)在双架构按实际视图步长复测，
  同机 16 步记录一致，同槽递推区和页尾受保护。维持独立开关，未验证设备传参。
- [稳定 ABI 的输出元数据复用](system/ring/abi/README.md)已把共享槽送到真实 PyTorch AOTI 和
  ACL 描述符边界，页距和非零偏移均保留，每次 UPDATE 少一次输出元数据提取。
  [真实构造器交接](system/ring/abi/graph/README.md)已把槽位和状态号直送延迟消费队列。
  [图填充](system/ring/abi/graph/padded/README.md)覆盖一行扩至二、四行和 127→128 换页。
  卷积可见填充区，递推只能消费活动行。
- [两组表与槽位](single/row/join/capacity/bounded/README.md)在 2048 和 8192 项下均保留尾部清理。
  常态两组合计四个逻辑程序，上游六个。循环次数与硬件占用仍需测量。
- [单次对齐收集](system/ring/abi/graph/aligned/README.md)对比独立对齐核加图输入核，
  15 步由 30 次提交降至 15 次。
  [直接对照原版](system/ring/abi/graph/aligned/host/original/README.md)时两边各有一次 JIT 调用，
  原版另有三次非空复制与一次减法。主机线程时间配对下降 Arm 6.71%、x86 8.95%，
  各 8/8。JIT 终点为空，原版写操作在 CPU 同步执行。不能按提交数推断设备加速。
- [完整生成器](norm/tile/reserve/native/README.md)已把 UB 预留从 196352 B 落到 58304 B。
  [纯向量调度](norm/tile/reserve/vector/README.md)保留 158 个 AIV 工作项和 16 次启动，
  按源码计划省去 79 个空 AIC 工作项。额外[零步长除法实验](norm/tile/reserve/broadcast/README.md)
  尚无设备操作数支持证据，未放入交付包。

## 优先级

| 方向 | 已观察到的结果 | 保留条件 |
| --- | --- | --- |
| [主机长度和图边界](README.md) | [单请求双架构](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52472625683)的输入准备线程时间配对下降 30.80% 和 30.93% | 两端 21/21 组下降。主机计时使用预先构造的描述符、CPU 复制替身，排除设备提交、图捕获与模型 |
| [单行输入合并](single/README.md) | 上游分派选中 15 次一行解码图，位置与采样从 30 次调用变为 15 次，少 15 次查询边界复制 | 容量四，启用 FULL_DECODE_ONLY 且实际捕获一行图。CPU 只模拟捕获完成标志 |
| [动态请求行号](single/row/README.md) | 在单行方案上再省 15 次独立行映射复制，启动参数携带 i32 行号，核内写出 int64 | 独立补丁。只用于图外准备、同步主机计数和新映射独占内存的场景 |
| [单行槽位映射](single/row/slot/handoff.md) | 动态行号进入上游 prepare_attn，两组的槽位网格从四个程序降到两个。两次跨页和切换请求均匹配 | 只限单卡且工作区每组 512 项。保留禁用组和全尾部清理，未减少提交次数 |
| [C++ 连续写回](single/coalesce/README.md) | 在上条内核的真实 910B2 适配器 IR 上，17 处写回合并为 8 处。两版 IR 各自编译为本机代码并复现 15 份完整输入摘要 | 编译器选项单独启用。保留 73 字节的热行写入，仍需验证 UB 对齐和物理指令 |
| [Triton 状态搬运](../state/README.md) | 两行 gather 或 scatter 的逻辑程序数各从 1024 降到 128，冷行不读旧状态 | 仅预填充调用，必须保留未选页、页间填充和后继解码语义。总状态字节未变 |
| [C++ 冷分支变换](../state/sink/README.md) | 在真实适配器 IR 上把零填充放回冷分支，两个精度路径均通过 MLIR 验证 | 只验证了独立构建的 C++ 变换。需检查完整后端会否重新提升或消去相同操作 |
| [TileLang 多块历史](../history/first/README.md) | 1024 token、两头，合并历史写回节省 448 KiB。满足正零等条件再少 256 KiB 和两个矩阵乘 | 长提示专用。短提示 64 行不计该节省，无法认证输入值域时只保留单写 |
| [TileLang 系数分组](../history/coeff/README.md) | 在单写版之上整核显式 PIPE_ALL 从 2080 次降至 544 次。其他事件和下游输出不变 | 同一个 1024-token 示例。独立于首块跳过，未验证二者叠加或真实吞吐 |
| [Triton 末态保留](recurrent/README.md) | 真实非原地递推的预填充状态分配和写入各从 128 MiB 降至 2 MiB，所有 79 个读出同机逐位一致 | 仅供 32 个等量 Q/K/V 头、没有回滚与中间检查点的固定调用，不能计入默认 fla_npu 的收益 |
| [QKV 视图直达卷积](packed/README.md) | 每层 64 行预填充少 1 MiB 临时分配，少各 1 MiB 逻辑读写，两步状态和投影不变 | 需核实安装的 FLA 可读行距，固定镜像版本偏旧，保持关闭 |
| [连续 QKV 与直接写满输出](packed/dense/README.md) | 64 行准备时少写 512 KiB，掩码访问从七处变为零。保留连续 QKV，双端验证 262144 个输出 | 与视图方案互斥。仅全量有效、非捕获的确定性写满场景，单独启用 |
| [FLA 单行卷积等待合并](system/ring/handoff.md) | 默认解码的真实 UPDATE C++ 路径，每步 112 对显式事件降至 96 对，15 步保留全部状态和输出 | 固定的独立 FLA 源码和 Arch22。需核对部署版本、设备队列顺序与目标 SKU |
| [FLA 多行搬运](system/ring/rows/README.md) | 在等待合并基础上，权重和历史按行距批量搬运。每步 DataCopy 源码调用从 192 降至 80 | 512 列、16 个任务、三行状态紧密排列。有效读写字节不变 |
| [FLA 紧凑槽距](system/ring/rows/tile/README.md) | 在前两项基础上，单任务 InitBuffer 申请总和从 188416 降到 23552 B，两端均通过完整请求 | 只选实际宽度为 512 的固定单行分支。待核实编译后的预留和时延 |
| [分组递推直读卷积输出](packed/heads/README.md) | 16 个 Q/K 头和 32 个 V 头。省去递推前另一份 1 MiB 连续化，状态分配及有效写入各从 128 MiB 降到 2 MiB | 只适用不读取中间状态的替代递推。和等头数末态方案互斥 |
| [分组递推的门控归一化](norm/README.md) | 16 个 Q/K 头与 32 个 V 头。Triton 去掉 10112 字节统计写入，解码 5 个掩码访存点降至 0，双架构各自保留全部投影输出 | 仅推理 out= 分支。解释器截断与最近偶数舍入曾产生通道分歧。[独立原生对照](norm/tile/reserve/vector/consumer/README.md)同机逐步一致，设备待验 |
| [TileLang 权重重复](norm/tile/repeat/README.md) | 两条 AscendC Mul 替代一次权重展开与乘法。每个向量任务的 UB 最高使用字节少 8192，全部输出逐位相同 | InitBuffer 预留、GM、显式屏障不变。需核实设备编译后的指令与收益 |
| [TileLang 倒数压缩](norm/tile/compact/README.md) | 在权重重复基础上，Brcb 每行只展开 8 项，UB 最高使用字节再少 7680，79 行全部输出不变 | 仍预留 196352 字节，设备需核对步长、同步和实际驻留 |
| [TileLang C++ 模板和缓冲复用](norm/tile/scratch/README.md) | 平方、倒数和分母共用工作区，UB 最高使用字节降至 58304，比最初少 24 KiB | 不变更预留大小与 GM 访存。单独模板补丁，未接入默认插件 |
| [Triton 广播折叠](norm/fold/README.md) | 原生 MLIR 验证 16/16 反馈相同，未减少栈分配站点 | HFusion 对通用算子有合法性限制，HIVM 已有对应广播内联。否决额外设备补丁 |
| [两条 DSL 的配对投影](../gemv/README.md) | 省 792 KiB 逻辑访问，仅约 0.85%，每步仍需读取 90 MiB 权重 | 暂不作为租机理由。TileLang 生成代码和 Triton 解释器的舍入证据分开看 |
| [Arm SIMD 直接替换](../gemv/kunpeng.md) | [oneDNN 分派](../gemv/evidence/dispatch/aarch64/diagnose.json)后激活及下游误差超过 0.001 | 拒绝统一末次舍入。[源码推导的每 640 列舍入](../gemv/acl/README.md)逐位复现当前样本 |
| [NEON 分段舍入](../gemv/acl/paired.md) | Neoverse-N2 直接 CPU 库对照 34.92 → 23.57 ms，配对下降 32.59%，x86 默认库位差使该策略失效 | 单线程、未预打包、固定离散输入。[vLLM 热态处理器](../gemv/acl/prepack/README.md)实际选中 brg:sve_128，最终 1770 项位差，否决直接替换 |
| [独立解码首用布局](../gemv/acl/prepack/probe/README.md) | N2 构造与首次 MLP 线程时间 121.89 → 77.42 ms，9/9 配对下降，少重排 135 MiB | 只适用首步 M=1。混合模式重排从 6 次增加至 8 次，拒绝开启 |
| [Arm 两种分块布局直转](../gemv/acl/prepack/reorder/README.md) | N2 单线程 64 行、15 次单行、再 64 行，整段 MLP 从 393.16 降至 330.67 ms，9/9 配对下降，中位降幅 15.89% | 仅限固定的两种权重布局双向切换。稳态解码未改善，鲲鹏机型需先核实实际分派 |
| [Arm 三线程分块重排](../gemv/acl/prepack/reorder/team/README.md) | N2 的两层 MLP 按 64→1→64 行执行，八次换形直转，8/8 配对下降，中位降幅 19.41% | 无新常驻副本。[x86 回退](../gemv/acl/prepack/reorder/team/control/README.md)与[完整 CPU worker](../gemv/acl/prepack/reorder/team/worker/README.md)已验，鲲鹏另验 |
| [Arm 保留预填充布局](../gemv/acl/prepack/retain/README.md) | 单线程直转基线上，单层往返九对配对下降 16.16%，额外常驻上限 135 MiB | [两层实接](../gemv/acl/prepack/retain/layers/README.md)仅第一层命中。默认 Arm 多线程不启用该方案，不外推至全模型 |

[第 73 号位置的交叉验证](norm/native/README.md)把解释器的 BF16 截断和后续 CPU
投影区分开。两份原生适配器和 TileLang 在这个位置的归一化结果相同，投影仍可能出现并列第一。

## 补丁交接

- 基础源码和许可证分别见[版本清单](../sources.json)、[vLLM](../LICENSE.vllm)、
  [Triton](../LICENSE.triton)、[TileLang](../LICENSE.tilelang)。主机补丁锁定 Ascend
  `5275f4bf`，其父类与输入 Triton 内核另锁 vLLM `82b18633`。这是接口快照组合，
  没有在真实 NPU 安装包中验证版本兼容性。
- 在 Ascend 源码根按顺序应用 [lengths.patch](../lengths/lengths.patch) 和
  [graph.patch](../lengths/graph/graph.patch)。按[构建说明](../lengths/README.md)用目标环境的
  CPython 与 NumPy 头文件编译 [长度扩展](../lengths/lengths.cc) 和[图边界扩展](../lengths/graph/graph.cc)。
  移除两个扩展并重启 worker 可退回原计算。先核对生产入口实际执行本地输入准备、同步解码
  和分离的解码图，检查图描述符是否带每请求 token 数。普通 FULL 配置不能自动视为满足。
  在此基础上才应用[单行补丁](single/single.patch)并放置[内核文件](single/single_decode.py)。
  打开 `VLLM_ASCEND_SINGLE_DECODE=1` 后才启用。若继续试验[编译器写回变换](single/coalesce/backend.patch)，
  须加上[头文件](single/coalesce/SingleDecodeStores.h)并重新构建对应后端。
- [状态索引补丁](../state/state-index.patch)独立作用于 Ascend 插件。
  [编译器补丁](../state/sink/cold-fill.patch)作用于 Triton-Ascend，默认关闭。
  [历史单写](../history/history.patch)和[首块跳过](../history/first/first.patch)需依次应用于
  TileLang-Ascend 示例，不能把示例路径当成服务的默认实现。
- 每个结果目录保留任务链接、提交、压缩包摘要及两端机器信息。数值比较以同机的配对为准。
  [预填充读出跨机差异](../history/first/README.md#跨机器读出差异)和
  [Arm 库对照失败](../gemv/evidence/library/aarch64/failed.md)都保留。

## 进入设备阶段的门槛

当前建议继续使用 CPU。后续只有在用户安排目标设备后才执行上机验证。

1. 先确认服务版本、批次、图模式和目标函数实际命中。记录各次调用的调度和张量元信息，
   不收集客户提示词。未命中则结束该方向。
2. 使用相同模型、输入、采样配置和图预热，先核对每步输入、位置、长度、状态页与生成结果。
   任一硬性不变量异常，关闭对应候选，单独定位。
3. 分别测主机 CPU 时间、设备提交与执行耗时、TTFT、逐 token 延迟和吞吐。
   同一设备交替次序，单独揭示图重编译、冷启动和主机空闲。保留原版回退，不把不同基线的节省相加。
