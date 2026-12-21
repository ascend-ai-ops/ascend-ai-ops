# 首版双片能力审计与全域优化验收基线

下表沿用首版两片的 29 章和改动前的代码基线，便于追查原始承诺。新版调整为架构片 12 章、业务片 9 章，单独记录本轮新增的[全域组合筛选与微型解码对照](global-ops.md)。

**基线结论**　架构片 16 章中有 10 章、业务片 13 章中有 5 章具备可复用的局部机制。合计 15 章有局部证据，14 章仍以设计为主。两条完整业务链都缺少现场验收记录。最扎实的证据来自 CPU 上的训练、工具租约、回执核对和受限调度。最重要的缺口在于把业务目标、资源实况与执行权限连在一起，并在故障中验证自动处置和人工接管。

## 统计范围

- 总控仓固定在 [bb308ed](https://github.com/lsjfy-open-com/ascend-ai-ops/blob/bb308ed2837f01f56397d25b585fbffd89370470/platform.lock.json)，Ray 分支固定在 [a32f35c](https://github.com/lsjfy-open-com/ray-ascend/blob/a32f35c3cf99bf0aab417f0ef23337c18addcbda/ci/cpu_cluster.sh)。总控清单锁定的 Ray 默认基线仍为 [17a9666](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50637177030)。16 份候选摘要的状态均为 `review`。候选机制可作为局部证据，不代表默认组合已升级。
- **P** 代表有直接相关的局部代码以及测试或合成实验记录。**D** 代表该章核心动作只有设计、剧本或相邻机制，未找到对应的可执行闭环。P 和 D 均不代表生产验收。相同机制可能支撑多个章节，章节还包括引子和总结，不能把章节占比换算成项目完成率。
- [CPU 实验环境](https://github.com/lsjfy-open-com/ray-ascend/blob/a32f35c3cf99bf0aab417f0ef23337c18addcbda/ci/cpu.Dockerfile)使用一台主机、两个容器、两个 Ray 节点和合成工具。文中链接定位固定版本代码、设计条目或历史运行记录。摘要与原始归档分开核验，文中未重新执行历史实验。右侧验收条件均为建议。
- 章节编号依成片排序，时间向下取整至秒。业务片中的园区客户、工单和资源冲突为场景推演，不代表天翼云已采用本方案。

## A　从全局调度到人工接管

局部机制 **10/16**，设计 **6/16**。沿着同一次节点失联事件，分别检查服务是否恢复、旧资源是否释放、人工权限能否安全交还。

| 章节 | 时间 | 核心能力 | 级别 | 基线证据与差距 | 下一项验收 |
|---|---|---|---|---|---|
| A01 | 00:00 | 节点失联，何时唤醒人 | D | [在线副本处置设计](https://github.com/lsjfy-open-com/ascend-ai-ops/blob/bb308ed2837f01f56397d25b585fbffd89370470/docs/AI-Ops.md#L314-L324)提出停写和复核，缺少与故障时钟、责任人绑定的升级流程。 | 注入瞬时故障和持续失联。前者按预案恢复，后者到期只通知对应值班人一次。 |
| A02 | 00:08 | 人批预案，系统默认执行 | P | [指令顺序测试](https://github.com/lsjfy-open-com/ray-ascend/blob/a32f35c3cf99bf0aab417f0ef23337c18addcbda/ci/test_cpu_tenants.py#L159-L173)核验了暂停和恢复的版本冲突。命令由测试程序发出，尚无可追查的人审预案。 | 绑定操作者、批准版本、范围与有效期。撤权或越权时停止写入，保留观察。 |
| A03 | 00:18 | 七层协同 | P | [总控依赖计算](https://github.com/lsjfy-open-com/ascend-ai-ops/blob/bb308ed2837f01f56397d25b585fbffd89370470/control.py#L26-L56)可列出受影响组件，[Ray 训练与执行](https://github.com/lsjfy-open-com/ray-ascend/blob/a32f35c3cf99bf0aab417f0ef23337c18addcbda/ci/cpu_cluster.py#L274-L315)有局部调用链。尚缺一笔业务贯穿七层的证据。 | 用统一任务号追溯目标、模型、引擎、调度、隔离、运行时和实际设备，回收结果可反查原请求。 |
| A04 | 00:28 | 现场本体与授权探查 | P | [现场规划](https://github.com/lsjfy-open-com/ray-ascend/blob/a32f35c3cf99bf0aab417f0ef23337c18addcbda/ci/cpu_cluster.py#L626-L687)对 Ray 逻辑资源和调度器替身核对 5 类条件，始终返回 `execution_authorized=False`。未对齐物理卡和租户订单。 | 通过稳定标识去重同一张卡，过期、跨租户、故障域未知时阻止对应变更。 |
| A05 | 00:40 | 在线保底与训练分派 | P | [配额对照](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50744082383)按两租户的合成工具调用计算等待与重试。没有真实在线流量和训练相互争卡。 | 同时施加推理峰值与训练请求，先保在线时延和租户预留，再比较训练进度与最长排队。 |
| A06 | 00:50 | 区分监控断流与节点故障 | P | [运行期采集](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50756951008)有 17 次工作容器回环采样。[缺帧测试](https://github.com/lsjfy-open-com/ray-ascend/blob/a32f35c3cf99bf0aab417f0ef23337c18addcbda/ci/test_cpu_quota.py#L96-L112)使证据失效。缺少独立心跳和请求探针联诊。 | 分别中断采集器、服务进程、主机。只断采集时不得迁移或扩容，记录待核实原因。 |
| A07 | 01:01 | 自动存档、摘流与隔离 | D | [处置顺序](https://github.com/lsjfy-open-com/ascend-ai-ops/blob/bb308ed2837f01f56397d25b585fbffd89370470/docs/AI-Ops.md#L305-L324)尚在设计中。[重试日志](https://github.com/lsjfy-open-com/ray-ascend/blob/a32f35c3cf99bf0aab417f0ef23337c18addcbda/ci/cpu_recovery.py)只记录重试授权状态，不能还原告警、路由与模型版本。 | 先固化事件、路由、权重和回退点，再停止向旧实例派发。重启后仍可查证动作顺序。 |
| A08 | 01:13 | 跨故障域恢复与回退 | D | [执行者替换](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50721127905)在原 CPU 节点更换工具 Actor。没有跨故障域重建在线模型、逐步切流和业务回退记录。 | 只在独立故障域建立兼容副本。试流量结果或尾时延越界就退回健康路径，无备用时报告缺口。 |
| A09 | 01:24 | 服务正常与资源归还分别核验 | P | [租约超时测试](https://github.com/lsjfy-open-com/ray-ascend/blob/a32f35c3cf99bf0aab417f0ef23337c18addcbda/ci/test_cpu_lease.py#L11-L35)证明超时不释放逻辑容量。缺少真实资源清单与服务探测的双重对账。 | 模拟服务已恢复而旧租约无回执。保持占用并禁止复用，直到资源清单与终态回执一致。 |
| A10 | 01:32 | 只接管异常部分 | P | [租户排空实验](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50711891975)阻止提前恢复，对端租户仍有进展。尚无人工接管单、节点级写锁或超时升级。 | 同时派发两个租户的任务。接管只冻结指定范围的自动写入，其他节点继续运行，过期指令不得解封。 |
| A11 | 01:44 | 按区域、租户、服务和节点下钻 | D | [本体关系设计](https://github.com/lsjfy-open-com/ascend-ai-ops/blob/bb308ed2837f01f56397d25b585fbffd89370470/docs/AI-Ops.md#L213-L225)定义依赖关系，未提供一次事件的跨层查询及影响分析。 | 从区域追到具体租约、变更和受影响请求。缺少关联时标注未知，不跨租户暴露明细。 |
| A12 | 01:55 | 人工按粒度下达指令 | D | [字段所有权与接管设计](https://github.com/lsjfy-open-com/ascend-ai-ops/blob/bb308ed2837f01f56397d25b585fbffd89370470/docs/AI-Ops.md#L305-L312)未落实为区域、队列、节点三级授权和影响预览。 | 预演三种范围，实际只隔离三号节点。十分钟后要求复核，不能自动扩大范围或解除隔离。 |
| A13 | 02:06 | 核验与交还控制权 | P | [排空和持久化重试测试](https://github.com/lsjfy-open-com/ray-ascend/blob/a32f35c3cf99bf0aab417f0ef23337c18addcbda/ci/test_cpu_tenants.py#L134-L190)阻止早退和重复授权。尚无人工交还与业务、资源、审批三方记录。 | 注入过期回执、身份不符和业务探测失败。任一失败都保留接管，全部通过才交还并归档。 |
| A14 | 02:18 | 双层 RSI 与提案方法改进 | P | [影子审核](https://github.com/lsjfy-open-com/ray-ascend/blob/a32f35c3cf99bf0aab417f0ef23337c18addcbda/ci/cpu_shadow.py#L52-L80)分开记录战役信号和战略待审状态，战略分为空。未运行模型审核或新旧提案器盲测。 | 固定新目标、起点及总预算，对照直接提案和先找反例两种方法。独立留出评估，分别决定策略与提案器是否升级。 |
| A15 | 02:32 | 驳回高风险提速策略 | P | [保护任务反例](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50637177030)每组 104 次调用，总成功数 84→88、保护任务 8→4，影子规则建议拒绝。未验证影片中的人工驳回流程。 | 回放跳过释放确认导致重复分配的案例。隔离底线应先阻断，审核人再记录理由，旧策略继续生效。 |
| A16 | 02:44 | 扩权与关键决策归人 | D | [独立审核设计](https://github.com/lsjfy-open-com/ascend-ai-ops/blob/bb308ed2837f01f56397d25b585fbffd89370470/docs/AI-Ops.md#L338-L346)要求权限和版本校验。未见跨角色审批、限域授权和撤权执行。 | 提案者不能自批。批准仅对限定范围和后续窗口有效，撤权后留存审计并恢复最近可信版本。 |

## B　天翼云的一个晚高峰

局部机制 **5/13**，设计 **8/13**。公开产品信息用于定义场景。合成实验没有直接调用运营商的模型网关、装维工单、知识库、订单或计量服务。

| 章节 | 时间 | 核心能力 | 级别 | 基线证据与差距 | 下一项验收 |
|---|---|---|---|---|---|
| B01 | 00:00 | 晚高峰三类业务并发 | D | [晚高峰演练设计](https://github.com/lsjfy-open-com/ascend-ai-ops/blob/bb308ed2837f01f56397d25b585fbffd89370470/docs/operator-scope.md#L44-L50)未在同一资源池重放报修、模型请求和租户训练。 | 固定到达时间、故障和容量，比较原调度与候选调度，三方结果同时列账。 |
| B02 | 00:10 | 装维、企业、租户三方责任 | D | [责任与授权清单](https://github.com/lsjfy-open-com/ascend-ai-ops/blob/bb308ed2837f01f56397d25b585fbffd89370470/docs/operator-scope.md#L52-L63)缺少订单到责任域和可操作字段的运行时映射。 | 同一企业同时购买 API 与独享算力，两份订单分别核验读写权限、服务目标和升级责任人。 |
| B03 | 00:20 | 来电与同一光口关联 | D | [内部装维 I01](https://github.com/lsjfy-open-com/ascend-ai-ops/blob/bb308ed2837f01f56397d25b585fbffd89370470/docs/operator-scope.md#L15-L16)定义了关联需求。未对接接入网拓扑和报修事件。 | 三户同源、一户异源，打乱到达顺序，验证不会误并异源事件，保留每份原单。 |
| B04 | 00:31 | 合并现场核查，逐户验收 | D | [装维验收 I01](https://github.com/lsjfy-open-com/ascend-ai-ops/blob/bb308ed2837f01f56397d25b585fbffd89370470/docs/operator-scope.md#L15)尚无人工确认、派单和分户恢复状态机。 | 三单关联一次现场核查。两户恢复只关闭两单，未恢复一户继续跟进。 |
| B05 | 00:42 | 星辰 TokenHub 服务组与额度 | P | [工具配额测试](https://github.com/lsjfy-open-com/ray-ascend/blob/a32f35c3cf99bf0aab417f0ef23337c18addcbda/ci/test_cpu_quota.py#L14-L52)涵盖尝试序号和余额。未接服务组、模型授权或 Token 计量。 | 按服务组压测问答和批量摘要。额度不足时排队或拒绝，已开始输出的流式请求不得静默重放。 |
| B06 | 00:53 | 检修助手查档案和库存 | D | [企业检索与工具 A02、A04](https://github.com/lsjfy-open-com/ascend-ai-ops/blob/bb308ed2837f01f56397d25b585fbffd89370470/docs/operator-scope.md#L27-L29)仍为场景设计。表格合成工具不处理设备档案和备件系统。 | 检查项目授权、引用的维修单和库存版本。撤权后不得从缓存返回原资料。 |
| B07 | 01:06 | 建单超时与回执核对 | P | [丢失回执实验](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50717814505)找回 1 次只读工具回执，额外调用为 0。未证明外部写操作只发生一次。 | 模拟已写未回、未写、结果不明。按原请求号查单，确认未写才补发，未知转人工，核对实际工单数。 |
| B08 | 01:18 | 现场断网自治 | D | [现场接入设计](https://github.com/lsjfy-open-com/ascend-ai-ops/blob/bb308ed2837f01f56397d25b585fbffd89370470/docs/AI-Ops.md#L205-L215)缺少一体机离线模型、知识缓存、授权过期处理及恢复对账。 | 断网期间只开放授权仍有效的本地查询，云端写入挂起。联网后按请求号核对，防止重复写入。 |
| B09 | 01:29 | 专属卡不可借用 | P | [租户授权测试](https://github.com/lsjfy-open-com/ray-ascend/blob/a32f35c3cf99bf0aab417f0ef23337c18addcbda/tests/test_site_plan.py#L56-L79)拒绝越权或过期的逻辑资源计划。未接独享订单及物理设备。 | 复现独享池空闲、共享池耗尽。核对订单、物理卡号与租约，跨租户占用必须为零。 |
| B10 | 01:38 | 共享池优先保抢修与在线推理 | P | [依赖与预算对照](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50739240521)按合成任务比较完整服务和受保护服务。没有业务保底、真实卡争用与扩容审批。 | 只延后可延后的新增训练，观察在线尾时延、抢修完成和训练饥饿。超预算时提交缺口，不自主扩容。 |
| B11 | 01:52 | 托管续训与客户自管分流 | P | [训练进程替换](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50728309395)由内存检查点 v9 继续 8 批到 v17。[续训对照](https://github.com/lsjfy-open-com/ray-ascend/blob/a32f35c3cf99bf0aab417f0ef23337c18addcbda/ci/test_cpu_control.py#L135-L158)检查重复批次和损坏状态。未覆盖整机故障或客户授权分流。 | 托管任务从独立持久化检查点恢复并比对连续训练。自管任务只交诊断报告，不触发重启。 |
| B12 | 02:05 | 三方共同验收 | D | [验收记录设计](https://github.com/lsjfy-open-com/ascend-ai-ops/blob/bb308ed2837f01f56397d25b585fbffd89370470/docs/operator-scope.md#L61-L63)未贯通工单、回执、租约和账单。 | 复算每户恢复、实际建单数和专属资源归属，任一底线失败即拒绝扩大试点。 |
| B13 | 02:17 | 脱敏演练后分步授权 | D | [三次联合演练](https://github.com/lsjfy-open-com/ascend-ai-ops/blob/bb308ed2837f01f56397d25b585fbffd89370470/docs/operator-scope.md#L44-L50)尚无获准脱敏样本、复测记录或开通签收。 | 先离线重放，再只读观察，最后按动作逐项审批。每次扩围前演练撤权与回退。 |

## 从全域资源自管理看联合提效

在每个客户的权限、服务承诺和预算内，怎样让同一批资源完成更多合格任务？以下为后续试验设计，所有指标先量基线再约定阈值。

| 联合决策维度 | 对应章节与现有依据 | 下一步要一起测什么 |
|---|---|---|
| 客户目标与底线约束 | A02、A04、B02、B09。已有逻辑授权和保护组测试。 | 固定服务等级、数据边界、租户独享、预算和最大等待。先剔除越权或无法满足底线的方案，容量不足时列出最小缺口。 |
| 模型、卡型与引擎 | A03、A04、B05。已有 CPU 训练轨迹和[进程能力探测](https://github.com/lsjfy-open-com/ray-ascend/blob/a32f35c3cf99bf0aab417f0ef23337c18addcbda/ray_ascend/actor_survey.py)，物理绑定未验证。 | 对同一任务固定模型权重、精度和输入，组合卡型、设备可用内存、运行时与推理引擎。按实际设备绑定、正确率、首字时延和合格吞吐筛选。 |
| 拓扑与带宽 | A04、A06、A08。已有[故障域未知时拒绝冗余计划](https://github.com/lsjfy-open-com/ray-ascend/blob/a32f35c3cf99bf0aab417f0ef23337c18addcbda/tests/test_site_plan.py#L80-L89)的测试。 | 联合考虑机内互联、跨机带宽、存储吞吐与故障域。注入链路拥塞和网络失联，测恢复耗时、迁移流量以及对其他租户的干扰。 |
| 容器冷热与资源回收 | A07、A09、B08。[进程租约实验](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50747257258)覆盖 64 组回收，其中 26 组中断。 | 分别测冷启动、预热和复用，拆分拉镜像、加载权重、首个合格响应和清理时间。核对残留占用、预热成本和跨租户数据隔离。 |
| 成本与有效产出 | A05、A15、B12。已有调用、超时、重试与等待计数。 | 归集设备占用及空闲预留、存储、网络、迁移和人工介入成本。按同一账期比较每个合格任务的总成本，缺账时保留待核状态。 |
| 训练与推理争用 | A05、B05、B10、B11。已有[保护组对照](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50651750401)和训练断点恢复。 | 同时施加在线请求、工具调用、采样和训练，记录推理尾时延、保护任务达标率、有效训练步数、抢占损失和最长等待，防止牺牲单一租户换取平均值改善。 |
| 治理与双层 RSI | A10 至 A16、B13。已有规则影子建议，缺少独立的提案器对照。 | 战略层冻结新目标、底线和预算，战役层对照资源组合。独立审核人按未见窗口复算收益和退化，分别记录策略采纳、方法升级和授权变更，禁止自批。 |

### 建议的首次联合对照

1. **固定输入**，保存订单权限、模型与镜像版本、资源清单、请求到达序列和故障脚本，分别覆盖无备用单机、有备用多节点和多租户共享池。
2. **只改变计划**，在相同目标和预算下，比较原调度与联合优化方案。把采集断流、旧租约无回执、外部写入超时和断点恢复纳入同一轮。所有未完成、重试、延后和人工介入都记账。
3. **先判底线，再判收益**。发生越权、重复写入、重复分配或受保护业务不达标就拒绝。关键观测或成本证据缺失时待审。通过后比较同预算合格任务数、单位合格任务成本和最差租户结果，报告无法兼得的取舍。
4. **验证改进能否重现**，保留独立未见窗口，按同一起点、同一新目标与同一预算重测提案方法。单次策略获胜不自动改变默认组合或提案器。
