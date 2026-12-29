# GDN 短序列门控的 CPU 验证与昇腾调度

**先验证 Triton-Ascend 热绑定和 32 头短网格。** 两者都能接入现有的图外门控。TileLang 的任务裁剪和行广播已通过生成代码回放，适合已有 TileLang 路径的场景。仅为这个算子更换后端或租卡，现有证据还不够。

本轮只用 GitHub 托管 Linux CPU。所有速度数字均来自 CPU，输入为确定性投影和权重。未运行 NPU、鲲鹏 920 实机、完整 Qwen 服务或真实客户流量。补丁保存在实验分支，服务默认路径不变。

## 入口与验收

1. [双架构工作流](../.github/workflows/gdn-cpu.yml) 让 vLLM-Ascend 真入口在 Triton CPU 解释器上执行。在独立环境中，用发行版 Triton-Ascend 的原生编译器把同一内核降到面向 910B2 的 Linalg，检查掩码、地址和写入。
2. 同一工作流用真实 CPU 张量进入 Triton-Ascend JIT、C++ 特化和启动器参数封送，再交给 TileLang 生成的 CPU 门控。交换两组张量地址，核对门控、64 步读出和末态，再计时热调用。
3. [AscendC 工作流](../.github/workflows/gdn-ascendc.yml) 通过 TileLang 的 TVM 和 C++ 生成器输出 A2 内核。保留生成的设备函数体，用同步 CPU 接口模型执行。64 行完整块或 17 行尾块的状态继续交给下一行解码，不能重置。
4. [跨组件验收](bridge/join.py)把实际 vLLM BF16 调用、发行版 Ascend JIT、[启动参数包](bridge/packet.cc)和第三步生成的 [ARM](bridge/aarch64/live.cc) 或 [x86](bridge/x86_64/live.cc) 源码接在一起。每次按当次参数包将输出在前的 Triton 参数转成输入在前的 TileLang 顺序。复用原生后端及缓存策略，在编译边界把目标替换成同步 CPU 模型，设备号、流和向量核数由测试驱动提供。

最低验收要求两端都完成对应链路，每个有效输出恰写一次，回退形状保留原调度。主机 FP32 与混合精度回放分别核对数值参考。两端各自比较改动前后，跨架构核对输入、计数与误差。浮点数学库和归约顺序不同，跨架构末态不要求同一摘要。

### BF16 请求计时约定

[双架构实测与阶段占比](evidence/timing.md)给出每请求的分母、冷启动边界、异常窗口和下一项候选。关探针后，批量特化路径两次门控合计为 Neoverse-V3 上 278.37 µs、EPYC 9V45 上 312.81 µs。两端各占含 FP64 消费的同步 CPU 请求不到 0.8%。下文 FP32 实验的配对降幅不适用于这条链路。

- 入口沿用 [52327496719](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52327496719) 的 [join.py](bridge/join.py)。一次请求是 64 或 17 行 prefill 加一个后继 token。两个请求轮换四组地址和模拟流 17、23、23、17。输入及初态预先生成，计时从调用 vLLM 包装函数到消费本步输出为止，解码直接接收上一末态。
- 发行版空 HookChain 经 JIT 交给 [packet.cc](bridge/packet.cc)，从当前六个张量和动态标量封送，按输入在前的顺序同步回放已归档的 A2 函数体，再把 g、beta 交给 [advance](ascendc/replay.py) 生成读出和末态。参数特化只影响主机启动的一部分，FP64 递归和带检查的回放可能掩盖它。分别报告完整请求及其中的门控调用，不能把两者相加。
- 双架构仅跑 bridge，保留原版和批量特化的原始时间、版本与输出摘要。初始化、主机编译及首次安装单列，设备编译未发生。热态用线程 CPU 时间拆分，保留未归属时间，关掉内部探针复核门控及完整请求，并记录墙钟。诊断、断言、参考计算和摘要不计作收益。
- 最低验收为每版一个缓存项，换址后槽位、流、门控、读出、末态及下一 token 通过原校验，计时路径复核相同输出，分项能还原各自分母。沿用原有回退证据，不重跑其他试验。Neoverse 仅作 Arm 代理。

### 有序热查询的单项验收

[上一轮](evidence/timing.md)的批量特化作为基线。候选只在无缺省补位、绑定顺序不变、尾部全是不可变标量且位置标量不按值特化时，把关键字顺序和标量校验并入 C++ 前缀检查。这样能省掉 Python 逐项遍历和临时元组。仍由当前请求提供张量与动态行数，每次查当前内核缓存。未命中走发行版 binder，不支持的新入口保留原前缀实现。

沿用 BF16 包装、空 HookChain、参数包、同步回放及递归消费，64+1、17+1 各占一半。换址和切换模拟流后对齐四步的门控、读出、末态摘要，确认动态标量、关键字变化、张量类型和缓存失效时的行为。只在两种 CPU 上跑这条链。关掉内部探针，12 对窗口交替先后，每窗四轮两种请求。比较每请求两次门控及完整链的线程 CPU 时间，另记墙钟。每架构要求门控配对节省中位数为正、至少 9 对获胜、两种执行顺序中位数均为正，完整请求配对中位数不能倒退。未通过则只归档实验，不推荐替代基线。

**结论为保留原批量特化。** [5860c89](https://github.com/ascend-ai-ops/ascend-ai-ops/commit/5860c89845751a3d2f853ef5ff37771939895a5d) 的[双架构运行 52436112781](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52436112781)只执行了这项配对。两端门控都有稳定节省，Arm 完整请求未达到预设条件。停止这项优化，不追加重测。

| 每请求配对节省，正数表示候选更快 | [Neoverse-N2](evidence/aarch64/lookup.json) | [EPYC 9V74](evidence/x86_64/lookup.json) |
|---|---:|---:|
| 64+1 门控 CPU | 15.66 µs，12/12 | 10.85 µs，11/12 |
| 17+1 门控 CPU | 6.80 µs，10/12 | 19.66 µs，11/12 |
| 混合门控 CPU | 11.14 µs，2.90%，11/12 | 17.14 µs，4.01%，11/12 |
| 混合门控 CPU，先基线 / 先候选 | 10.23 / 12.72 µs | 14.25 / 19.77 µs |
| 混合完整 CPU | −25.34 µs，−0.064%，5/12 | 277.84 µs，0.144%，7/12 |
| 混合完整墙钟 | −28.51 µs，5/12 | 292.06 µs，7/12 |

完整 CPU 的差值随先后顺序换向。先基线与先候选分别为 Arm +85.66 / −29.60 µs、x86 +515.06 / −1,040.63 µs。共用 FP64 消费部分在两端的配对差值中位数分别为 −31.72 和 +267.95 µs。没有证据把完整链的波动全部归因给热查询。这里的 Arm 是代理，主机型号与上一轮不同，不做跨轮耗时相减，未运行鲲鹏或 NPU。

[C++ 与绑定补丁](bridge/triton-lookup.patch)叠加在 [triton-prefix.patch](triton-prefix.patch) 之后。复用六个张量的原生前缀检查，按原生特化键检查动态标量，关键字名和值逐个核对对象身份。命中后仅将不可变关键字尾部接在当前实参后。基线没有安装新匹配入口。两版各保留一个缓存项，校验窗各命中四次且重算键零次。换址、模拟流、四步数值摘要与上一轮相符。额外核对了缺缓存、关键字顺序及值变化、dtype、布尔与宽整数、动态行数与浮点参数、data_ptr 异常。

[配对驱动](bridge/lookup.py)共用同步目标，两版各自持有 JIT 缓存。依赖为 Triton-Ascend 3.6.0.post3、Triton 3.6.0、PyTorch 2.10.0+cpu、pybind11 3.1.0、Python 3.12.16、GCC 13.3，复用 TileLang-Ascend 0.1.4 A2 源码。每窗四行原始记录按调用位置累计纳秒。每对先用基线减候选，再除以请求数，取各对中位数。百分比按每对相对节省取中位数，阶段中位数不可相加。用 `python3 -B gdn/evidence/lookup.py` 离线核对[索引](evidence/index.json)、摘要和判定。

### 批量特化前端的归因验收

只测保留的 prefix 路径。[此前的前端区间](evidence/timing.md)从 invoke 到 backend.jit_run，既含两次 torch.empty，又含 Triton 的网格调用、运行选项、模拟设备与流、预运行钩子和缓存入口。输出仍归调用者所有，不能预设两次分配都可删除。先按每请求绝对时间分开这些区间，才能判断优化分派的上限。

从原 vLLM BF16 包装函数进入发行版 JIT，仍用当次六个张量、空 HookChain 和模拟流启动同步 A2 回放，再把 64 或 17 行末态交给后继 token。两架构仅执行此前端诊断和关探针复核。最低验收为前端边界逐次有序，子区间之和等于前端，门控与消费能还原完整 CPU 时间。两种窗口末轮的 g、beta、读出、末态摘要均需与独立校验相同，四步输出保持独立存储，换址、流号和一个缓存项均保留。记录探针影响，不以诊断差值声称性能收益。

[前端分段结果](evidence/frontend.md)显示，五轮中两端的输出分配语句均比网格分派耗时长。Arm 和 x86 每请求分别为 26.18 和 53.83 µs，含读取 dtype 和设备的成本。因此先验证输出创建，保持 JIT 分派、输出生命周期和生产默认路径不变。

### 输出创建的单项验收

入口为 `gdn/bridge/allocation.py`，两版都从 vLLM-Ascend 的 `fused_gdn_gating_patch` 进入原批量特化。只在短网格、普通连续 BF16 输入下，尝试用 `a.new_empty` 创建 FP32 的 g，用 `b.new_empty` 创建同类型的 beta，省去显式构造设备和传递 beta 类型。仍逐次分配，不复用调用者持有的存储。子类、特殊布局、其他类型和非短网格走原分配语句。只在实验副本叠加补丁。

两版分别持有一个 JIT 缓存项。通过空 HookChain、当前张量与模拟流、启动参数包和同步 A2 回放，把 64、17 行各自的末态交给下一 token。核对换址、两版同时存活的输出与输入存储互不重叠、分配回退、四步门控、读出和末态。用同机原版做逐字节对照，另按原容差核对 FP64 参考。

单独记录构造输出形状到构造网格之前的线程 CPU，含资格判断和两次分配，仅供诊断。关探针后沿用上面的 12 对交替窗口和每窗八个请求。两架构各自要求混合门控配对节省中位数为正，至少 9 对获胜，两种顺序中位数均为正，完整请求配对节省中位数非负。任一失败即保留原分配路径。

**保留原来的 `torch.empty`。** [运行 52440989397 的配对结果](evidence/allocation.md)中，候选的门控在 Neoverse-V3 上只赢 6/12 对，在 Xeon 6975P-C 上只赢 3/12 对。数值、回退及独立存储通过。停止该候选，不将补丁加入默认路径。

### 短网格准备的单项验收

入口为 `gdn/bridge/gridprep.py`。沿用原批量特化、短网格和 `torch.empty`。只改 vLLM-Ascend 包装函数里选择网格的计算。对普通整数，正行数 n 在一轮向量核内放得下，等价于 ⌈n/8⌉ 不超过当次核数。候选把这个块数直接用作启动数，保留 32 头、单序列位置及 1 至 64 行限制，其他类型使用原表达式。每次 eager 调用重算，不复用缓存中的旧网格，不改变图捕获重放。

先比较单波边界、超限、行数上限、其他头数和非普通整数的网格及启动参数。真实 BF16 调用仍经空 HookChain、当次张量、模拟流、C++ 封送、同步 A2 回放和递归消费。核对 64+1、17+1 换址后的门控、读出、末态及后继解码，要求两版同机逐字节一致并通过原 FP64 参考检查。单独诊断读形状与取核数、选择网格两个区间，判定只用关探针的十二对交替窗口。两架构均须门控至少赢九对，混合门控和两种顺序的配对节省中位数均为正，完整请求配对中位数不倒退。否则保留原式。

**保留为 eager 主机候选。** [双架构运行 52442959733](evidence/gridprep.md)中，每请求门控在 Neoverse-N2 节省 19.218 µs，12/12 对获胜，在 EPYC 9V45 节省 30.142 µs，10/12 对获胜。Arm 完整请求的配对节省中位数为正但只有六对获胜。暂不声称稳定的端到端加速。复用时只在 [ascend-grid.patch](ascend-grid.patch) 上叠加 [vllm-gridprep.patch](bridge/vllm-gridprep.patch)，保留原批量特化和 `torch.empty`。生产路径、设备内核和捕获网格均未改动。

### 短网格启动闭包的单项验收

入口为 `gdn/bridge/dispatch.py`。两版都保留上一轮的短网格计算、原批量特化和 `torch.empty`。[锁定的 Triton 入口](https://github.com/triton-lang/triton-ascend/blob/89e4bfea95e050244baa9240811e497c7df1461b/python/triton/runtime/jit.py#L364-L370)为每次调用创建闭包，再把当次网格、warmup=False 和实参转发给 run。只在已知 JIT 类型、原分派且未编译、未捕获的短网格入口试验直接调用 run。保留当前流、钩子、特化、缓存、参数封送和同步 A2 回放。其他路径仍用下标启动。

核对四步调用的分派次数、预运行钩子所见实参、空 HookChain、换址和模拟流，检查通用网格、捕获及不同分派的回退。两版 64+1、17+1 的门控、读出、末态和后继解码须同机逐字节一致，且通过原 FP64 参考检查。诊断从创建网格元组到进入 run，包含所有新增判断。关探针后按原十二对交替窗口判定。两架构各自的混合门控须至少赢九对，配对节省中位数和两种顺序的中位数均为正，完整请求配对中位数不能倒退。任一失败即保留原下标启动。

**保留原下标启动。** [运行 52444605263](evidence/dispatch.md)中，直接调用 run 的门控在 Neoverse-V3 获胜 9/12 对，配对节省中位数为 3.928 µs。EPYC 7763 只赢 7/12 对，且原版先跑时配对中位数倒退 0.480 µs。停止这项候选，后续仍用上一轮的短网格计算。

### 热查询的分段验收

入口为 `gdn/bridge/hotquery.py`。只测保留的短网格计算、下标启动、原批量特化和 `torch.empty`。以前的热查询总时间包含多个步骤。用当前版本实际安装的 lookup 入口及返回、六张量原生匹配和内核字典取值的调用及返回作为六个边界。其余三段分别是前置检查、参数拼接与逐项校验、命中后整理返回值。Python 主导的区间包括其中调用的辅助函数，不能当成纯解释器时间。保持原函数和缓存对象不变。

两端均沿用当次张量、模拟流、空 HookChain、C++ 封送和同步 A2 回放。64 和 17 行各接一次解码。最低要求为每步均完整命中一次、六个事件有序，分段能还原热查询、门控及完整 CPU 时间。诊断与关探针窗口末轮的门控、读出、末态和后继结果须与换址校验摘要一致，仍按原 FP64 参考检查。只比较同一诊断窗内各段的每请求绝对时间，关探针复核主指标，不把探针成本或两窗差额算作收益。

**保留当前缓存取值，下一项只检查原生匹配中的 dtype 查找。** [运行 52446693701 的五段归因](evidence/hotquery.md)显示，Neoverse-N2 与 EPYC 7763 每请求的热查询为 39.181 和 57.630 µs。三段 Python 控制的代码合计 23.389 和 35.858 µs。六张量匹配是 Arm 五轮中每轮最大的单段，均值 13.662 µs，x86 为 18.735 µs。内核字典取值仅占热查询约 5%。这些均为诊断时间。

### 热计划复用 dtype 的单项验收

入口为 `gdn/bridge/dtype.py`。保留短网格计算、下标启动、原标量与缓存逻辑、`torch.empty`。只在原生六张量前缀匹配中试验复用已核对的 dtype 和类型决定。建计划时按 dtype 哈希与 const 检查原生类型表。命中时逐项检查精确 Tensor 或 Parameter 类型及当前 dtype 对象，照常查询 data_ptr 和完整特化键。不保存张量或地址。元数据不符、入口缺失或不支持时保留原匹配或 binder 回退。

两端都用真实 BF16 包装、发行版空 HookChain、当次流和张量、C++ 封送和同步 A2 CPU 回放。64 和 17 行分别接后继解码，换址后门控、读出、末态须与同机基线逐字节一致并通过原 FP64 参考。另核对 dtype、const、子类、动态标量、缓存失效和指针异常，诊断只看原生匹配区间。关探针后沿用十二对交替窗口，每窗八个请求。每架构混合门控至少赢九对，配对节省中位数和两个顺序的中位数均须为正，完整请求配对中位数不能倒退。任一失败即保留原匹配。

**保留原前缀匹配。** [运行 52449126345](evidence/dtype.md)中，两架构原生匹配的诊断均值均缩短约 2 µs。关探针后，Neoverse-N2 门控只赢 8/12 对，Xeon 6975P-C 只赢 6/12 对，完整请求在 x86 倒退 24.922 µs。停止该候选，不加入默认路径。

### 热查询两侧的 JIT 开销

入口为 `gdn/bridge/jitpath.py`。沿用短网格计算、下标启动、原前缀匹配和 `torch.empty`。每请求包含 64 或 17 行和紧接的单行解码。沿已安装的 Triton-Ascend 调用链，分别记录小网格策略、普通启动检查、热查询、命中后的网格与参数准备、模拟元数据函数体、钩子与启动交接。到同步目标函数入口为止，后续 C++ 封送、A2 CPU 回放与返回合并列出，递归消费单列。只按同窗互斥区间定位开销，不把模拟函数、计时探针或断言算作可节省时间。

最低验收要求 Arm 与 x86 各有一次诊断窗和一次关探针窗。两窗均换址、换模拟流、使用发行版空 HookChain。核对门控、读出、末态和下一步的联合摘要与通过 FP64 参考的校验窗一致。诊断窗每步必须按序命中同一计划，区间之和须严格还原门控及完整请求。按两种长度和等权混合分别报告，关探针后复核主指标。本轮只归因，不改变启动策略。

**下一项只验证后端小网格判断。** [运行 52451531096](evidence/jitpath.md)中，排除热查询和模拟元数据函数体后，小网格策略在两端五轮都是剩余四段中最长的一段。Neoverse-N2 与 Xeon 6975P-C 每请求诊断均值为 14.249 和 14.502 µs。关探针后 Arm 完整请求少用 35.41%，优势来自 FP64 消费，门控多用 12.992 µs。本轮未改启动策略。

## 为什么先做这三处

历史 910B2 记录中，64 行 prefill 的 24 次门控设备时长合计约 0.382 ms。另一轮联合 Q/K 采样中门控包装共 5.04 ms，含主机和探针成本。两次采样不能相减或加总。门控即使在设备上变快，对整条前向的收益也有限。

- [Qwen 权重](https://github.com/vllm-project/vllm/blob/627fb034d86f5bea46c7b7302e07b820ea9a6e6b/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1048-L1059)是 Parameter。[Ascend 调用者](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L1233-L1252)把两个权重直接传给门控，Chunk32 还会要求原始 b。只测普通 Tensor 会漏掉重复绑定。
- [原网格](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/ops/triton/fused_gdn_gating.py)在 64 行时只有一个 program 写有效行。只改 tile 大小仍留下动态循环和行跨度，必须检查后端实际输出。
- [TileLang GDN](https://github.com/tile-ai/tilelang-ascend/blob/d1c87a487f6075b1299dcbc7c4864b23ef76630e/examples/xllm_kernels/fused_gdn_gating.py#L152-L199)在判定有效块之前读入并复制权重。先消除无效任务的准备工作，再压缩有效任务的逐行复制和同步。

## 1　Triton-Ascend 主机侧

[补丁](triton-prefix.patch)同时修改 [specialize.cc](https://github.com/triton-lang/triton-ascend/blob/89e4bfea95e050244baa9240811e497c7df1461b/python/src/specialize.cc#L272-L337) 和 [block_batching.py](https://github.com/triton-lang/triton-ascend/blob/89e4bfea95e050244baa9240811e497c7df1461b/third_party/ascend/backend/block_batching.py#L294-L371)。把连续的 6 个位置张量一次送入 C++，每个仍调用原生 handle_tensor，核对完整类型键、const 属性和特化值，保留 data_ptr 异常。缓存只留元数据。启动器仍从当次参数取地址。派生类、对齐敏感模式、类型变化、缓存未命中和缺少新符号等情况退回上游逻辑。

在 24 次带 Parameter 的调用中，原路径跨 Python 边界进入 native_specialize_impl 共 288 次，计算缓存键 24 次。候选进入批量入口 24 次，未重算缓存键。内部逐张量特化仍执行。普通 Tensor 已能使用上游热绑定，降幅较小，ARM 和 x86 分别为 3.68% 和 4.88%。

| [主机实验](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52320538484) | 原版 µs | 批量特化 µs | 配对降幅 | 胜出 |
|---|---:|---:|---:|---:|
| Neoverse-N2 | 45.915 | 41.972 | 8.66% | 10/10 |
| AMD EPYC 7763 | 45.742 | 40.232 | 12.00% | 10/10 |

每窗 1,536 次，交替顺序。表中时间为各方案线程 CPU 时间中位数，降幅为逐对相对节省的中位数。墙钟降幅分别为 8.67% 和 12.01%。[主机驱动](ascend_host.py)使用预热缓存、模拟设备与流，关闭动态复用。[C++ 桥](launcher.cc)用上游 ArgLayout、convertArgument、pointerValue 对接相同的 64×32 FP32 CPU 门控。计时含同步门控，排除编译和递归消费。实际设备队列、流切换和图捕获没有计时。

[独立的 BF16 联通验证](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52327496719)在 Neoverse-V3 和 EPYC 9V45 上使用真实发行版的空 HookChain 对象。两次预热后按 64、1、17、1 行交替输入，四组输入使用 16 个不同地址，模拟流号依次为 17、23、23、17。两版各用一个缓存项，原版重算 4 次键，补丁重算 0 次。每个参数槽的地址与当次张量一致。两组 prefill 和后继解码的结果摘要均与本架构独立回放相同。这一步只作正确性验收，原计时驱动将空 hook 简化为 None。跨后端适配仅存在于测试中。

## 2　鲲鹏方向的 CPU 内核

[生成的 C 循环](host.py)每行重算各头的负指数。[C++ 实现](gate_math.cc)将每次调用的这部分指数计算从 2,048 次减到 32 次，不跨请求缓存权重。ARM 依照[鲲鹏编译指南](https://www.hikunpeng.com/doc_center/source/en/kunpenghpcs/hpcindapp/tngg/topic_0221266042.html)使用 `-march=armv8.2-a -mtune=tsv110`，用 NEON 四路向量和 [glibc 向量函数](https://codebrowser.dev/glibc/glibc/sysdeps/aarch64/fpu/bits/math-vector.h.html)，不启用 fast-math。先屏蔽超过 softplus 阈值的指数输入。x86 使用四路 SSE 作为可移植性对照。

| [同一热绑定下的计算](vector.py) | 原始 µs | 外提 µs | 外提并向量化 µs | 原始到向量化配对降幅 |
|---|---:|---:|---:|---:|
| Neoverse-N2 | 41.960 | 34.599 | 18.232 | 56.55% |
| AMD EPYC 7763 | 40.467 | 33.818 | 23.056 | 43.10% |

每窗 1,152 次，三种执行顺序取全排列两轮，各自 12/12 胜出。[ARM 反汇编](evidence/aarch64/simd.calls)和 [x86 反汇编](evidence/x86_64/simd.calls)均出现对应的 expf、logf 向量调用。实测 glibc 2.39，目标系统缺少这些符号时保留标量实现。所有变体与 FP64 参考相比，门控、读出、末态最大绝对误差分别为 9.03e-7、4.43e-8、1.04e-8 以内。这里所有方案都使用上一节的批量绑定，两个百分比不能相加。数据常驻 NPU 时也没有把门控搬回 CPU 的依据。

## 3　Ascend 短网格与编译结果

[短网格补丁](ascend-grid.patch)只在序列维为 1、32 头、1 至 64 行且一轮向量核容纳得下时开启。每个 program 覆盖 8 行完整头，保留行尾掩码。新增 SHORT_32 编译期参数默认关闭，直接调用者可继续用原语义。可用向量核按 48 建模。

| 64 行、32 头 | 上游 | 仅改网格 | 网格与编译期条件 |
|---|---:|---:|---:|
| program 数 / 空 program 数 | 48 / 47 | 8 / 0 | 8 / 0 |
| 解释器每个输出的逻辑槽位 | 98,304 | 2,048 | 2,048 |
| Linalg 中的循环 / 动态行跨度 | 2 / 4 | 2 / 4 | 0 / 0 |
| [条件分支 / 有符号整除](evidence/linalg-sites.json) | 4 / 1 | 4 / 1 | 2 / 0 |

[仅改网格](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52319100434)后仍有两重循环。[最终编译与解释器](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52319557301)通过两种 beta 分支，65 行回退的 raw 版本与上游 Linalg 摘要一致。两种主机生成的各版 Linalg 摘要也一致。[lower.py](lower.py)运行 triton-ascend 3.6.0.post3 的原生 TTIR 与 ttadapter，给版本查询指定 9.2.1 以选择[编译策略](https://github.com/triton-lang/triton-ascend/blob/89e4bfea95e050244baa9240811e497c7df1461b/third_party/ascend/backend/compiler.py#L594-L608)。未安装 CANN，未生成 npubin。静态槽位和操作数不等于物理指令数。

[8 组解释器输入](evidence/aarch64/grid.json)覆盖 FP32、混合 BF16、原始 b、17 行、单行、65 行和 31 头。各架构内新旧输出均逐字节相同。Triton 3.6.0 的 CPU 解释器将 FP32 截断成 BF16，64×32 的 sigmoid 与 PyTorch 就近舍入有 1,044 个值不同，最多相差一个 BF16 表示间隔。原始 b 完全一致。该现象不能判定 NPU 的舍入方式。

## 4　TileLang-Ascend 任务与广播

[任务补丁](tilelang-tasks.patch)先保留原有分块，按编译容量而非当前请求行数计算最多需要多少块，按每个 block 两个子任务向上取整。[七组调度回放](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52316013424)核对逐行覆盖和跨块事件。容量 262,144、实际 4,097 行时保持原排布。默认大容量不会自动获得固定 64 行特化的收益。

[行广播补丁](ascendc/tilelang-broadcast.patch)只改 32×32 完整 UB 的权重展开。通过[官方发行版](https://github.com/tile-ai/tilelang-ascend/releases/tag/TileLang-ascend-v0.1.2.000-release)的 C++ 生成器，确认 1∶2 映射、GetBlockIdx 除二、GetSubBlockIdx、4,096 字节临时区和两个带工作区的 Broadcast 调用点。发行版与锁定提交的门控及 utils 源文件相同，底层头文件存在版本差异。[生成入口](ascendc/emit.py)只选择 A2 存储规划，未调用设备编译器。

| [64 行预填充的生成代码回放](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52322881703) | 上游 | 裁剪任务 | 裁剪并广播 |
|---|---:|---:|---:|
| block / 有效向量任务 | 48 / 2 | 1 / 2 | 1 / 2 |
| UB 逐行复制 / 广播调用 | 6,144 / 0 | 128 / 0 | 0 / 4 |
| 显式 SetFlag / PipeBarrier | 3,168 / 3,212 | 66 / 110 | 4 / 50 |

[同步接口模型](ascendc/replay.h)按生成偏移检查 UB 和全局内存边界、事件配对和输出唯一性。原样执行设备函数体，用 CPU 数学库代替 AscendC API，按最近偶数模拟 CAST_RINT。未展开 Broadcast 内部的同步和搬运，未模拟并发、流水线和指令周期。回放的 a、b 和输出 beta 是 BF16，偏置与 A_log 是 FP32，与 vLLM 混合精度用例的 BF16 偏置有区别。

[状态交接](ascendc/replay.py)用 32 个头各自的 128×128 递归状态。三种排布在本架构内对两条序列逐字节一致。相对 FP64 数学参考与舍入后的 beta，读出和状态最大绝对误差分别不超过 2.78e-8 和 7.53e-9。下一步解码复用编译容量 64 的内核，以核对交接和边界。线上融合解码可能跳过独立门控。

## 5　大容量内核按实际行数启动

[动态网格补丁](ascendc/tilelang-live-grid.patch)把计算放进 [C++ 生成器输出的主机启动行](evidence/ascendc-launch.json)。原始设备分工和每任务块数保持不变。令实际行数为 N，每块 R 行，原有 T 个任务，每个 block 有两个向量子任务。

1. 原算法分配给每个任务的块数为 K = ceil(ceil(N/R)/T) = ceil(N/(R×T))。
2. 按原顺序，编号 i 的任务起始行为 i×K×R。如果这一行已越界，其后任务全部没有输出。因此只需启动 ceil(N/(2×K×R)) 个 block。实际表达式对零分母和零启动数做保护，业务验收仍限正行数。
3. K 必须由原任务数推导。若缩小网格后重新划分工作，原来执行的跨块事件和尾行位置都可能改变。

[双架构验证](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52325187503)固定容量 262,144 行、每块 32 行、原有 96 个任务。在同一架构上，移除启动表达式后，两份生成源码完全一致。执行的是编译器生成的 C++ 启动表达式。表中的静态对照与动态候选都已使用行广播。

| 实际行数 | 原 block 数 | 动态 block 数 | 验收内容 |
|---|---:|---:|---|
| 1、17、64 | 48 | 1 | 两组 prefill 和后继解码，五版门控、读出和状态逐字节一致 |
| 65 | 48 | 2 | 首个跨 block 尾行，广播 192 → 8 次，输出一致 |
| 3,072 | 48 | 48 | 仅核对启动表达式 |
| 3,073 | 48 | 25 | 97 块交给 49 个有效任务，广播 192 → 100 次，保留 48 对跨块事件，输出一致 |
| 262,144 | 48 | 48 | 仅核对启动表达式 |

3,073 行时 K 从 1 变成 2，原分工本身只有 49 个任务有输出。动态网格保留这些任务及同一 block 内的一个空任务。数值回放覆盖到 3,073 行。大容量下的单行搬运跨距、设备编译和图捕获时的启动参数仍须在目标环境核实。捕获后冻结的网格不能直接复用于更大行数。

[GM→UB 模板补丁](tilelang-copy.patch)单独作用于 d1c87a48 的 [common.h](https://github.com/tile-ai/tilelang-ascend/blob/d1c87a487f6075b1299dcbc7c4864b23ef76630e/src/tl_templates/ascend/common.h#L481-L546)。[描述符回放](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52313971547)将每个连续输入块由 32×64 B 合成 1×2,048 B。a 和 b 合计仍为两次调用、4,096 B。跨距、尾块、空块、超限和 int4 均保留原路。该补丁没有与旧版发行包头文件混编，只有描述符级证据，优先级最低。

## 复用与下一阶段

- [源码清单](sources.json)锁定上游提交及摘要。Triton-Ascend 对应 triton-prefix.patch，vLLM-Ascend 对应 ascend-grid.patch。TileLang-Ascend 的验证顺序为 tilelang-tasks.patch、ascendc/tilelang-broadcast.patch、大容量时再加 ascendc/tilelang-live-grid.patch。先在匹配提交执行 `git apply --check <补丁路径>`，再执行 `git apply <补丁路径>`。DMA 模板保持独立。各仓许可随附。
- 两个工作流仅在实验分支匹配相关改动时触发，也支持手动入口。[证据索引](evidence/index.json)记录任务、提交、CPU、软件版本、下载时校验的压缩包 SHA-256 和保留文件摘要。运行 `python3 gdn/evidence/check.py` 只读取归档，复核配对统计和跨架构一致性，不运行内核。
- 等用户提供设备后，先确认实际请求命中独立门控，区分动态图外 prefill 和整图 replay，记录版本、形状、偏置类型、融合选择和调用次数。如果被融合绕过，停止这条设备实验。
- 先对同一批 64 行和 17 行输入核对原版及候选的 g、beta、读出、末态和下一 token。分别测主机改动与网格改动，记录线程 CPU、设备 kernel 时长、TTFT 和吞吐。关闭探针复核业务指标。TileLang 只在业务已走该后端时比较任务补丁与叠加广播，核对真实工作区、同步和尾块。发现数值或状态异常即回退。
