# Ascend AI Ops · 联调与验证记录

## 单订单验收索引

**[值班交接单](docs/duty-handoff.md)**　[历史交接 52468640903-1](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52468640903) 在 `95849dc` 通过，仅复用订单 `52459599721-1`。单来源 66 条序列，Grafana 后台 16 个面板的 65 条业务读数相符。未新增订单或计费，未验浏览器渲染、现场监控和客户签收。[归档原件](examples/handoff-52468640903/order-history.json) · [作业与制品摘要](examples/handoff-52468640903/verified.json) · [核对方法](observability/README.md#单笔值班交接与独立复查)

[原版复算](docs/operator-entry.md)只对当次提交、运行和尝试有效。两笔业务拒收应复算一致、输出 `lab_accepted=false` 并非零退出。缺原单的中断不计入业务验收。不同宿主和窗口不能直接比较提速。

| GitHub CPU 订单 | 版本与结论 | 证据范围 |
| --- | --- | --- |
| [52459599721-1](examples/order-52459599721/verified.json) | `5e70cd3` 最新通过 | [交付](examples/order-52459599721/delivery.json)与[决策](examples/order-52459599721/decision.json)核对末步 384 条轨迹、768 个生成 token 的行为对数概率、净四步计费、独立加载与客体回收。客户关单挂起。 |
| [52457746059-1](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52457746059) | `f7c1b90` 中断 | 导入失败，只有准入制品，无原单、交付或审核结论。更新数与计费未知。 |
| [52450972517-1](examples/order-52450972517/verified.json) | `096d10d` 通过 | [交付](examples/order-52450972517/delivery.json)与[决策](examples/order-52450972517/decision.json)覆盖在线派发、宿主核账、末步传输、容器推理和 Linux 客体回收。未采集 Agent Lightning 轨迹。 |
| [52438731757-1](examples/order-52438731757/verified.json) | `b3fd3da` 通过 | 宿主独立收回 208 批账目。后续容量和双层审核为离线派生，原单无末步传输。 |
| [52435826737-1](examples/order-52435826737/verified.json) | `cac9f64` 拒收 | 908/932 条普通命令按时。决定后 16/16 按时，全单仍有 24 条迟到，观测到计量队列满额等待。 |
| [52432617007-1](examples/order-52432617007/verified.json) | `8577610` 拒收 | 908/952 条普通命令按时。站点限制和训练反馈可核对，发送前停顿原因未知。 |
| [52426247524-1](examples/order-52426247524/verified.json) | `c25660d` 通过 | 在线决定生效后，原执行器交付 16/16 条新到命令。 |
| [52215406551-1](examples/order-52215406551/delivery.json) | 12 月 28 日旧基线 | 分组交付 896/896。无参数 `python3 -B operator_entry.py` 复核第 41 批，`decision` 查看旧单调度评审，`serial` 对应另一笔串行记录。 |

## 各项独立验证

[回流时的训练槽转交](docs/reentry.md)用 `python3 -B reentry_evidence.py` 核对两机四次回流、七段用时和计量。两机分别提前约 51 和 6 毫秒交付结果，监控确认空闲均变晚。

[释放后的槽位复用](docs/returned-slot.md)用 `python3 -B returned_slot_evidence.py` 复核两机各 4 步训练计费、80 步试验、撤权及资源归还。[同一分组重复测量](docs/bracket.md)用 `python3 -B bracket_evidence.py` 复核 320 个窗口、32 项接单决策与参照波动。两个实验独立运行，未授予自动改派权限。

[同机拓扑和独跑参照](docs/topology.md)用 `python3 -B topology_evidence.py` 复核 64 个独跑、128 个并跑窗口。新流量下两种方法分别误接 3 项、2 项。用 `python3 -B reference_questions.py` 复核算力、文件系统和模拟路径三类依赖。没有变更执行授权。

[双租户双池](docs/cotenant.md)用 `python3 -B cotenant_evidence.py` 复核 128 个同步窗口和 16 项留出决策。两种改派均挽回 2 项、误接 1 项，没有放行。主机内分池不代表跨站迁移。

[静态注意力与队列余量试验](docs/attention.md)用 `python3 -B attention_evidence.py` 复算 64 窗、源权重和图版本、开销、两种判断及失败清单。新流量有 13/16 对通过全部门槛，两层均未升级。

[Ray-Ascend 规划与联合接单预测](docs/forecast.md)同时保留子仓双节点摘录、四机事前判断和两批后续测量。运行 `python3 -B forecast_evidence.py` 可重算 32 个后续任务。误接从 9 个降至 1 个，未获准发布。

[四机容量对照](docs/learning-probe.md)运行 `python3 -B learning_evidence.py` 从 16 个容器复核 32 组配对。单训 24 组达标，联合达标 10 组。单靠训练进度会误接 14 组。控制器未获得业务授权。

[主备与换机](docs/sharing-control.md)用 `python3 -B controller_evidence.py` 重放。旧控制器错误开启一次，恢复回执后零次。[同预算提案对照](docs/sharing-method.md)用 `python3 -B method_evidence.py` 从 18 个容器复算 72 窗、失败清单与三台执行机的训练范围。两项候选均否决，保留旧提案方法。

[同核与训练优先级复测](docs/cpu-sharing.md)共 128 窗。运行 `python3 -B sharing_repeat.py` 重建原始配对、训练门槛和失败清单。`python3 -B watch_evidence.py` 核对 [Prometheus 与 Grafana](observability/README.md) 的两次采集回放、只读进程和复测否决。

[两种撤回顺序与两条对照路径](docs/rollback-cross.md)及[同模型推理优化](docs/query-pair.md)各有 64 窗，运行 `python3 -B paired_archives.py`。用 `python3 -B query_work.py` 复算矩阵乘加量。独立的双节点报告使用 `python3 -B ray_query_receipt.py ../ray-ascend` 核验，子仓提交为 `5b1b39b`。[配额周期](docs/quota-cadence.md)运行 `python3 -B cadence_evidence.py`。

[重复对照](docs/paired-control.md)用 `python3 -B paired_evidence.py` 重放 36 窗。[调度策略与提案方法](docs/dispatch-policy.md)用 `python3 -B proposal_replay.py` 核验 72 窗和撤回依据，`python3 -B question_candidates.py` 输出待审问题。`python3 -B withdrawal_evidence.py` 独立核对两种顺序的 8 次回退、960 次尝试和 720 个原始批次。

[跨机收件与接替](docs/remote-post.md)运行 `python3 -B remote_evidence.py` 复核 4 个执行环境的九份消息。[企业助手预测复用](docs/command-reuse.md)运行 `python3 -B command_evidence.py`，重算两轮并发推理、按时回执、训练进度和容器开销。

[告警预留与计量等待](docs/wait-policy.md)运行 `python3 -B wait_evidence.py`，复核 4 笔跨仓订单、36 轮单独写入对照及上一轮的 8 个样本。[提交中断与冲销](docs/receipt-restart.md)运行 `python3 -B receipt_evidence.py`，核对原始记录并在新进程重演两种退出位置。

[训练订单跨机核账](docs/closed-order.md)运行 `python3 -B cut_evidence.py`，根据保留的订单重建 SQLite 文件，复现共同回退后的多计与封账副本的只读恢复。

[计量进程接替与流水回退](docs/meter-takeover.md)执行 `python3 -B takeover_evidence.py`，核对 12 份在线订单和独立三卷实验。进程方案因内存被否决，受限容器方案完成两轮对照。

[多租户回执与计量竞争](docs/receipt-contention.md)运行 `python3 -B meter_evidence.py`，核对两种文件布局、分批写入、故障回读、计量可见性和普通请求时延。

[接管、在途训练与告警计时](docs/inflight.md)运行 `python3 -B inflight_evidence.py`，重算从请求到达到持久化回执返回的五段耗时，核对两个控制进程退出、助手换版、旧提交拒绝和合成账单。

[备用算力和全域收益](docs/capacity.md)运行 `python3 -B capacity_evidence.py`，核对固定策略、留出流量、独立否决、隔离回退和训练校准开销。

[训练换机与人工接管](docs/relay.md)运行 `python3 -B relay_evidence.py`。四轮独立回放，分别核对备用容量、恢复时长、可读进度和合成费用。末轮增加项目版本和控制权验收。

[跨机续跑与直接加载](docs/migration.md)运行 `python3 -B migration_evidence.py`，检查两轮跨机校准、条件下载、恢复时间对照和晚高峰试用回退。

[晚高峰联合验收](docs/outage.md)运行 `python3 -B outage_evidence.py` 和 `python3 -B outage_states.py`，重算两个监控进程分别中断、两批告警共用一次未完成查询、训练交接、模拟冲正和全程时限。第三轮额外复算四个实际检查点的读回状态与两台 CPU 的差异，候选机暂缓迁移。

[工单接收、旧副本与计量争议](docs/recipient.md)运行 `python3 -B recipient_evidence.py`，重算服务仓 kind 演练、总控接收对账和两轮监控回放。仓库首页的跨仓专项验证单独固定代码版本和原始证据摘要。

[确认队列、两层审核与中断恢复](docs/confirmation.md)运行 `python3 -B proof_replay.py`。复算 288 个窗口的业务回执与两种目标，核对八次提交前后中断和 18 项面板。

[不规则到达与资源计时](docs/irregular.md)运行 `python3 -B runtime_evidence.py`。核对 Ray-Ascend 两节点的 26 次调用，总控仓 144 个单容器窗口及两项策略否决。[主备路径](docs/domain-evolution.md)运行 `python3 -B -m unittest test_protected_pair`，只核对声明依赖和合成容量。

[普通请求复测、相邻慢写、实时接管和单线程保护](docs/dispatch-evidence.md)运行 `python3 -B dispatch_evidence.py`。逐窗复核原始证据、策略决策、重复补做、资源回收与反例。自动推荐与实验执行分别记录。

[动态回执、进程退出和两层决策](docs/delivery-pressure.md)运行 `python3 -B pressure_archive.py`。复算两轮 288 窗、18,432 批、3,456 次训练更新和跨执行机补做。独立核对普通分组退化、未确认记录和提案方法否决。

[换版、跨执行机补做与监控](docs/delivery-handoff.md)运行 `python3 -B handoff_archive.py`。三轮重建 210 个窗口。按时交付、撤权失效、补做和最终计量单列。监控复算见[服务联调](observability/README.md)。

[双模型双后端与在线回退](docs/engine-change.md)运行 `python3 -B engine_archive.py`，复算固定后端、换版、回退提交前后进程退出与无请求间隔。每次结果按窗口世代、模型、后端、批序与输出摘要复核。

[队列机制分项与提案留出](docs/dispatch-factors.md)运行 `python3 -B factor_archive.py`。按执行机与流量类型复算两轮计时、三个搜索方法、两种目标及十二次进程内回退演练。

[在线推理与回归训练争用](docs/queue-priority.md)运行 `python3 -B slot_archive.py` 复查三轮 Ray 计时、逐台派发顺序、训练进度及目标和方法的单独判定。仅优先派发的四个候选被否决。加入合批后三个候选可复核，固定借用仍被否决，未发布。

[晚高峰告警接替与容量预留](docs/order-continuity.md)运行 `python3 -B -m unittest test_alarm_journal test_order_dispatch` 复核派发进程退出、未知结果、已完成回执与实时部署计划。独立订单审核使用 `--deadline` 单独判定时限。

[版本服务与订单复核](docs/version-recovery.md)运行 `python3 -B recovery_orders.py`，读取两轮归档并重算传输、模拟账单、验收和跨主机成本。运行 `python3 -B -m unittest test_version_store test_recovery_orders` 验证过期、额度、回退、恢复与跨订单混用。

[文件交接与消费校验](docs/file-identity.md)运行 `python3 -B -m unittest test_file_identity`。复查两种合同、旧句柄仍可读时的新进程结果和检查后发生变化时的误放行。

[迁移和接管](docs/manual-recovery.md)运行 `python3 -B manual_archive.py` 查看接管单，运行 `python3 -B -m unittest test_exhausted test_manual_case test_manual_archive` 核对正常选择、全部拒绝及隔离复测。

[迁移筛选和运行时对照](docs/screening.md)使用 `python3 -B -m unittest test_screen_archive test_screening test_receipt_precondition test_screening_methods test_image_pair test_reader_order` 复核首个差异即停、实际传输条件、时钟边界、方案选择和镜像构建。

[换主机和换卷](docs/replacement.md)运行 `python3 -B -m unittest test_recovery_site test_recovery_fence test_replay_ablation` 复核启动周期、过期、状态回退与数值差异。完整验证在 Journey 工作流中将 `replay_only` 设为 false。

[客户回执与文件可用性](docs/receipt-questions.md)通过 `python3 -B -m unittest -v test_receipt_questions` 复核 3 个开发样本、7 个挑战样本与实际导出校验。

[主控退出与额度接管](docs/budget-recovery.md)使用 `python3 -B -m unittest test_durable_budget test_journey_budget test_journey` 复核事务中断、两进程竞争、客户回执缺失和恢复机会防重。

[受限重试与恢复](docs/retry-budget.md)运行 `python3 -B journey_policy_replay.py` 查看预算、授权或回执缺失对继续条件的影响。端点及独立审核记录由 `python3 -B -m unittest test_journey_budget` 复核。

[同一托管订单全程验证](docs/tenant-journey.md)使用 `python3 -B -m unittest test_journey` 复核训练、故障和两种模拟账本。运行 `python3 -B journey_questions.py` 比较不同检查时机。

[训练检查点跨容器读取](docs/checkpoint-delivery.md)用 `python3 -B -m unittest test_checkpoint_delivery` 检查读取长度、传输授权、客户副本和下一步更新的一致性。

[文件交付中断](docs/file-delivery.md)运行 `python3 -B -m unittest test_delivery` 验证端点提交、发送中断、客户端退出、重复读取与两次模拟入账。

[同轮监控与文件授权](docs/site-window.md)用 `python3 -B -m unittest test_site_window` 复核 22 帧和独立文件端回执。运行 `python3 -B window_questions.py` 复查跨域取样策略的反例。

[只读网口和挂载探查](docs/site-path.md)用 `python3 -B -m unittest test_site_path` 复核实际断链与错挂卷。运行 `python3 -B site_replay.py` 检查 66 个离线组合。

[计量分叉与网络隔离](docs/meter-fork.md)用 `python3 -B -m unittest test_fork` 检查三卷接管证据，运行 `python3 -B fork_questions.py` 复核延后检查仍会失效的反例。

[跨 CPU 数值差异](docs/cpu-drift.md)使用 `python3 -B -m unittest test_numeric_trace` 校验首批和末步选取的浮点向量、观测边界与同机重复。运行 `python3 -B drift_questions.py` 核验四机末步参数与两类反例。

[计量端持久卷接管](docs/meter-volume.md)的五代容器记录由 `python3 -B -m unittest test_meter_volume` 复核。跨主机故障仍待验收。

[主控恢复与独立计量](docs/controller-recovery.md)在本机用 `python3 -B -m unittest test_restart` 复核进程退出、断连、冲正和争议记录。完整实验需重跑隔离容器工作流。

[文件发布、恢复与计量](docs/file-publication.md)在授权变更和发布进程退出后核对可见对象。运行 `python3 -B -m unittest test_file_gate test_publication_bill test_storage_grants` 和 `python3 -B file_questions.py`。张量复验需重跑工作流。

[共享存储并发授权](docs/storage.md)复用监控归档中的稳定帧。运行 `python3 -B -m unittest test_storage_grants` 复测两租户争用、撤权、排空、恢复和回执篡改。

[传输中途降速与方法留出](docs/burst.md)使用回环 TCP、Ray、Prometheus、Grafana 和受控接收端延时。运行 `python3 -B -m unittest test_burst test_burst_archive test_link_held test_margin_archive` 离线复核分片决策、告警授权、对照组和独立抽样。额外通路占用更多资源，未进入同预算比较。

[同场试验与原始回执](docs/confluence.md)同时运行 Ray 训推、Prometheus、Grafana、告警和文件复制。运行 `python3 -B -m unittest test_shared_link test_confluence test_service_budget test_transfer_budget` 核对事件时钟、传输预算、回收和冲正。运行 `python3 -B queue_questions.py` 复核评价规则在哪些场景失效。硬件网络及存储状态为合成输入。

[CPU 数值对照](docs/engine-lab.md)保留一次 CI 漏报与一次修复后的五组复测。运行 `python3 -B -m unittest test_repeat_contract test_repeat_archive` 检查同起点、同机重跑和退出状态。跨主机训练漂移仍待定位。

[网口、共享存储和文件系统](observability/README.md)的 11 帧合成指标已通过 Prometheus 与 Grafana 采集，再用于[训练租约回放](docs/training-lease.md)。4 次计算产生 2 步有效进度。运行 `python3 -B -m unittest test_path_metrics test_path_archive test_routed_archive`。跨轮模型摘要存在差异，不能宣称跨主机逐位复现。

[双容器分片恢复](docs/training-lease.md)已在隔离 CPU 网络完成。7 次计算形成 6 步有效进度。运行 `python3 -B -m unittest test_shards test_shard_archive` 核查回执，再运行 `python3 -B lease_questions.py` 复测授权反例。

[训练状态与续训结果](docs/training-lease.md)已在单机 Ray 交接后复算 18 个隔离样本。运行 `python3 -B -m unittest test_resume_archive` 可核验留存的租约、模型摘要与故障回执。

[跨域检查点实测与边界](docs/domain-evolution.md)覆盖本机 TCP、临时文件回读和合成故障。[两轮等预算评测](docs/held-method.md)共 144 个 CPU 窗口，未升级提案器。运行 `python3 -B -m unittest test_domain_ops test_holdout test_held_archive test_domain_archive` 离线复核。

[托管订单与推理部署](docs/order-serving.md)覆盖同一项目工单、训练、计量及独立 kind 服务回滚与 90 条受限灰度请求。[双入口试验](https://github.com/ascend-ai-ops/ascend-serving/actions/runs/51139233975)另发出 81 次请求，70 次送达，11 次去重。[写入 Pod 替换](https://github.com/ascend-ai-ops/ascend-serving/actions/runs/51184352712)另有 30 笔业务请求，29 笔结果可核对，1 笔在途结果未知。运行 `python3 -B restart_audit.py` 联合核对当前固定版本的前后两份证据。[同场用量核对](https://github.com/ascend-ai-ops/ascend-serving/actions/runs/51185610691)独立读取分类器完成记录，30 个模拟单位中 1 个有争议，整批暂停出账。[完整订单工作流](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/51193326642)同时在单机 SQLite 上重放[争议冲正](docs/order-serving.md)，保留 dispute 制品用于核查模拟角色与并发执行顺序。

[共享池训练交接与在线服务](docs/shared-pool.md)已同场运行微型推理、告警授权和训练恢复。[两轮采集中断联调](docs/blackout.md)已在同一次训练交接中验证告警保底、过期观测拒绝和恢复后再中断。

[托管训练接管与对账](docs/training-lease.md)已在隔离 CPU 上验证两个 Ray 进程的租约交接。[单槽位回收](docs/reclaim.md)已检查进程退出、Ray 可用容量及新任务准入。项目冻结指令和计费口径为模拟输入，物理设备归还待测。

[工具策略双运行时对照](docs/engine-lab.md)在两次独立 CPU 试验中完成四组并发训推比较。联合预测路径两次出现长等待，新增逐窗否决条件。后续探针发现长等待与回收重叠。固定数组记录组按时完成量提高，训练少 26 步，待轮换顺序复测。生产模型与昇腾引擎仍待验证。

[返回项目首页](README.md) · [查看总架构图](docs/overview.png)

## 企业助手与托管训练联合演练

[业务场景与反例](docs/business-ops.md) · [工作流](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/workflows/service-drills.yml)。本地运行 `python3 -B -m unittest test_incident_drill` 复核撤权、接管、恢复、防重与晚到账单。

## 调度、训练与安全审核

[同型双峰 84 窗](docs/placement.md)与[跨域审批演练](docs/business-ops.md)使用相同的 CPU 证据。安全状态和票据由测试提供，未接入客户安全系统。

## 波动标定与训练保护

[两轮共 84 个计时窗口](docs/calibration.md)覆盖同策略重复、双峰负载与进度保护。运行 `python3 -B noise_archive_review.py` 可离线重算阈值、不可达组及超时数。两种候选均未通过。

## 按实测积压控制训练

[两版控制器与 45 轮复核](docs/pressure.md)检验高峰错位、双峰和压缩负载。新增“必须实际触发限训”的审核条件，排除零干预产生的虚假改进。第二版压缩高峰三对中两对时延退化，保留原基线。

## 并发训推与真实时钟

[两次运行与原始计时](docs/clock.md)覆盖微型 Transformer 的固定时刻推理请求和并发策略学习。限训降低高峰 P95，但各组超时数相同，训练步数减少。保留原策略。运行 `python3 -B -m unittest test_clock_review` 可离线检查归档计时。[手动工作流](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/workflows/clock.yml)勾选 replay_only 可只复核已有证据。

## 运营商晚高峰联合演练

[场景、实测对照与限制](docs/operator-scope.md) · [最新运行](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/workflows/contract.yml)

运行 `python3 -B -m unittest test_evening` 离线核对第二轮回执及 21 个高峰起点。工作流的 evening 作业在隔离容器运行 Ray，监控服务共享回环网络。新运行的 evening 制品保留 14 天，下载解压后运行 `python3 -B evening_review.py evening.json 完整提交号`。审核器只按照回执核对容量、批次、截止时间和缺项，不执行策略或批准上线。

## 监控与引擎实验准入

[Prometheus 与 Grafana 隔离联调](observability/README.md)验证了真实查询、缺项告警、中断和恢复。[引擎实验](docs/engine-lab.md)按资源稳定时间、可用槽位、带宽及租约做准入。只使用合成资源历史，未在客户集群分配资源。

## 多仓联合管理

版本清单更新后运行 `python3 -B directory.py` 同步首页。离线回归会检查每个仓库是否在索引中出现一次。

**[公共上游与两条复测路线](docs/upstreams.md)** · [34 个上游版本](upstreams.lock.json) · [团队关联仓](docs/repositories.md)

1. 运行管理覆盖 Prometheus、Grafana、设备监控、容器、虚机与 Ray 调度，共 17 仓。[查询与告警模板](observability/README.md)可离线检查。
2. 训推优化覆盖 SGLang、vLLM、昇腾适配、训练框架、通信、编译与异构算子，共 17 仓。按芯片与任务选择复测范围，保留可复核的源码基点和[证据不匹配记录](examples/engine-pair.json)。

团队仓单列。RSI-Harness 是固定模型下训练和评测 Harness 的实验仓。控制权、环境适配、整体验收与版本决策归总控及客户授权链。

~~~sh
python3 -B control.py --inventory
python3 -B control.py --upstream prometheus/prometheus
python3 -B control.py --upstream sgl-project/sglang --chip ascend --task prefill
python3 -B control.py --comparison examples/vllm-review.json --chip cuda --task moe
~~~

## 负载切换与请求时延

[Ray dbdc8ae 双容器运行](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/51023584614) · [脱敏分批计时与复算结果](examples/load-candidate.json) · [独立复算器](load_review.py)

同一 CPU rollout Actor 在训练后使用版本 17 的固定权重。每个窗口重放相同的 32 条留出请求，逐批核对输出拼接后的摘要。每轮遍历三种策略，每种策略连续经过三个窗口。六轮遍历全部策略顺序，共 54 个窗口、1,728 次请求执行。窗口之间不保留积压。批量是上限，已有多少就处理多少，不等满批。

| 同时到达数 | 固定上限 4 | 固定上限 16 | 按窗口切换 4 → 16 → 4 |
| --- | ---: | ---: | ---: |
| 常态 8 | 1.011 | 0.536 | 0.970 |
| 高峰 32 | 3.611 | 1.193 | 1.213 |
| 回落 8 | 1.005 | 0.550 | 0.963 |

单位为毫秒。对窗口内 32 条请求的完成时间排序，取第 31 条，再取六轮中位数。固定上限 16 在高峰六轮均快于 4，配对差中位数为 −2.421 毫秒。高峰时切换组也用 16，与固定 16 各胜三轮。常态和回落时，固定 16 可一次处理 8 条，切换组需要两批，两阶段均六轮落后。暂不采用这条切换规则。

计时从一组请求在 Actor 内同时就绪开始，直到两枚 token 生成完成。排队到解码调用前，首 token 就绪以第二次前向入口近似。每组排空再送下一组，不含网络、Ray 传输、并行训练、等待凑批和冷启动。六轮共用一台主机，不能据此推算生产 SLA、昇腾收益或联合成本。

运行 `python3 -B control.py --load` 复算脱敏计时。持有原始 GitHub 归档时追加 `--archive cpu-report.zip` 可核验提交、模型和请求摘要、跨容器监控、训练与回收记录。保留原基线，禁止自动发布。

## 跨容器监控与调度准入

[Ray 65f067e](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50817213597) 在八个配额窗口之间验证采集中断和恢复。[独立复核](observability/README.md)按租户核对头节点观测、工作节点采集与沙箱租约。运行 python3 -B control.py --peer 检查[脱敏摘要](examples/peer-candidate.json)。这是单机双容器候选，默认 CPU 版本不变。

## 从微型模型到全局决策

[Ray 575285d](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50803907225) 对同一微型模型版本、同一个采样 Actor 和 32 个留出请求比较批量 4 和 16。两轮预热、四轮交替测量全部与全批输出摘要一致。每轮模型前向次数从 16 次变为 4 次。两次计时样本无法支持线上提速承诺。总控复核[脱敏候选](examples/batching-candidate.json)，不替换基线。

```sh
python3 -B control.py --batching
python3 -B optimize.py
```

前者校验实际 CPU 分批实验的证据链。后者使用独立的合成数据演示目标冲突，常态建议弹性合并，高峰建议增加常驻副本。后者不把上述解码计时换算成业务收益，不调用生产接口。下一步采集可比较的并发到达、业务质量、训练消耗、网络和容器成本，再做联动复测。

## 运营商业务与递归自我改进

[业务全景](docs/operator.pdf)把运营商自用、企业应用和算力租赁分开验收。[18 项接入范围与三次演练](docs/operator-scope.md)列出责任、证据与待确认的权限。场景是基于中国电信和天翼云公开信息的设计推演，尚未接入客户现场。

[提案器对照设计](docs/rsi-loop.pdf)保留战略与战役两层决策。目标变更只对后续窗口生效。两代提案器按同一新目标、同一起点与同一预算提出方案，再由独立评审盲测。策略采用与提案器升级分别决定。现有规则审核和合成反例不证明递归改进有效。

## 复测与证据

使用 Python 3.10 或更新版本的标准库。命令不联网，不检出子仓，不分配资源。

```sh
python3 -B -m unittest -v
python3 -B control.py --changed hccl
python3 -B control.py --changed sglang-npu
# 可选，使用已获授权的原始 Ray Actions cpu-report ZIP
python3 -B control.py --archive /path/to/cpu-report.zip
```

依赖图表示本项目参考组合的复测范围，包含运行依赖与集成关系。变更 HCCL 会触发调度、训推与服务回放复测计划。仅变更 SGLang 时只列该引擎、跨引擎评测和业务回放。列入计划不代表已调度。

无 ZIP 时仅检查脱敏摘要和锁定清单。有 ZIP 时先核对归档摘要，再提取节点、模型、Harness、留出结果与归还证据，并与样例逐项比较。固定反例中，两策略各调用 104 次，总成功数 84 升至 88，受保护任务从 8 降至 4。必须保留拒绝建议和空战略分数。此反例只适用于该基线。

GitHub Actions 只手动运行本仓离线测试，不申请跨仓凭据。运行前核对目标仓与分支、可用免费额度、在途任务和同提交去重。一次一台标准 Linux 主机，最长三分钟。测试通过只说明本仓契约成立。

## 组合升级与回退

1. 组件维护人提交候选 SHA、上游来源、变更范围、许可与测试记录。兼容矩阵按设备型号、主机架构、驱动固件、CANN、HCCL、torch_npu、框架和引擎分别锁版。当前只有 CPU 基线，昇腾图中节点均待验证。
2. 集成负责人审阅摘要，按依赖图展开复测。暂停解除后再核对两个工作树和原目录的暂停标记、分支、完整提交和 Actions 证据。变更暂停字段不能激活联调。恢复需要单独审查执行器。
3. 首次贯通以 task_id、attempt、模型与 Harness 版本、请求集摘要、子仓提交、租约和故障域关联两仓结果。推理基线 → 工具采样 → 训练更新 → 原请求集复测 → 资源回收。缺证、超时、越权或优先业务回退即停止切换。
4. 昇腾实机逐项核对真实设备绑定、通信、跨引擎输出与租约释放。交付需另附镜像摘要、物料清单、客户授权和回退演练记录。保留上一套完整组合，切回后分别验收业务和资源。总控仓不自动发布，不向上游写入。

## 训练轨迹候选组合

[969ad21 的 CPU 报告](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50640730688)验证两个 Ray 节点之间的自研轨迹接口。训练端核对 16 批轨迹和对应的有效工具租约，共 465,332 字节。第一个任务只接受第二次尝试。报告不包含原始轨迹。总控仓校验报告中的批次索引和摘要，不能据此重建原始训练数据。

```sh
python3 -B control.py --candidate
python3 -B control.py --candidate --archive /path/to/candidate-cpu-report.zip
```

[候选组合](examples/trajectory-candidate.json)只在内存中覆盖原组合。省略 --candidate 即核对 17a9666。两轮留出均为 32/32，训练成功数均为 4,746。初始模型摘要一致，监督训练结束时摘要已有差异，早于轨迹传输。保留原基线，待同机同权重复测。这两轮未使用外部轨迹管理，未验证昇腾硬件。

## 同机训练对照

[Ray 子仓 cfe6f34](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50650017563) 在一台 CPU 托管机、两个容器内运行。同一训练进程以相同种子独立初始化两个微型 Transformer，各自做监督训练。一条路径读取 Ray 原始对象，另一条读取 JSON 轨迹。每轮使用同一组采样动作与工具回执，权重和 Adam 状态一致才向采样端同步。

```sh
python3 -B control.py --paired
python3 -B control.py --paired --archive /path/to/paired-cpu-report.zip
```

[同机候选](examples/paired-candidate.json)登记初始化、监督训练与 16 次更新共 18 个版本。两条路径的权重摘要逐版一致，17 次优化器状态检查通过，留出 32/32。额外执行一次监督训练与 16 次更新，未增加工具调用。复用同一负载不能作为独立策略复测。旧基线和首个轨迹候选均保留。

仅指定 --paired 时检查摘要，提供归档后逐版复核报告中的双方权重摘要、优化器摘要序列及留出指标。优化器一致性由训练进程在生成报告前检查。跨托管机的监督训练结果仍有差异，原因未确认。下一步用新负载比较优先任务保护与重试策略，不改变本轮战略分数。

## 受保护任务调度

[Ray 子仓 8de7599 的合成对照](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50651750401)在 8 张独立取值的表上复用同一模型的 32 条指令。按预设种子分别排列到达顺序、保护组和故障，交替运行两种队列。每组 4 条，每张表最多执行 9 组。每组最多重试一次，超时也计费。新策略把保护组排在前面，仅对保护组立即重试，其余重试排到队尾。

| 每种策略各 288 次工具调用 | 合格 | 受保护合格 | 超时调用 | 重试调用 | 从未尝试 |
|---|---:|---:|---:|---:|---:|
| 立即重试 | 192 | 64 | 96 | 56 | 24 |
| 保护组优先 | 208 | 64 | 80 | 32 | 0 |

[候选记录](examples/priority-candidate.json)保留原有新任务优先反例的拒绝判定。新策略在 4 个窗口改善，4 个持平，任何窗口总量或单个保护组下降均应拒绝。当前仅建议复测。训练及留出 6,560 次、原对照 208 次、新对照 576 次，合计 7,344 次工具调用。两种策略的算力和耗时未配平。新数据仅覆盖合成表与调度条件，不能推断新模型指令、现场负载或昇腾性能。

```sh
python3 -B control.py --priority
python3 -B control.py --priority --archive /path/to/priority-cpu-report.zip
```

第一条命令检查摘要和历史基线隔离。第二条还原每个窗口的队列，核验到达顺序、重试、时限、成功数和总成本。下一步使用多租户并发和不同工具耗时复测，保留战略待审。

## 双租户工具执行与超时回收

[Ray 子仓 5b0209f](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50705652622) 释放训练 Harness 后，在同一 Ray 节点上分配两个各占一半逻辑容量的 Actor。每个 Actor 只持有自己 16 条合成指令和每次尝试专用的执行凭据。两轮互换快慢角色。每轮一个租户的 750 毫秒模拟调用超过 10 毫秒期限，另一个租户在慢调用结束前完成两组各 4 条指令的 40 毫秒模拟调用。两轮均先等超时任务结束，再重试并核验归还。

[双租户候选](examples/tenants-candidate.json)计入 40 次工具调用，其中 8 次超时，8 次重试，最终两租户各计 16 个正确结果。交叉凭据、错误回执及重放各拒绝两次。全流程合计 7,384 次调用。仅验证单机双容器中共享节点的逻辑分权和并发进展，硬件资源隔离、容器逃逸防护、真实多租户吞吐和生产安全均未验收。

```sh
python3 -B control.py --tenants
python3 -B control.py --tenants --archive /path/to/tenants-cpu-report.zip
```

带归档运行时检查租户与工作负载绑定、时限、重试顺序和同节点执行时间的交叠。总控仓只保存摘要，不保存执行凭据和原始轨迹。下一步验证租户中途暂停时的排空、拒绝新任务和独立恢复。

## 租户暂停、排空与恢复

[Ray 子仓 c658a54](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50711891975) 对两个租户轮流注入暂停。慢调用超时后仍占用租约，驱动暂缓恢复并拒绝新任务。只有收到匹配的终态回执、核对结果且收到下一版本恢复指令后才允许重试。另一个租户继续完成两组工具调用。

[恢复候选](examples/drain-candidate.json)沿用相同调用预算。两个租户各完成一次排空与恢复，合计拒绝两次提前恢复及四次派发，忽略四条重复指令和两条旧指令。控制状态在单一测试进程内维护，未验证控制面重启后的持久化恢复。

```sh
python3 -B control.py --drain
python3 -B control.py --drain --archive /path/to/drain-cpu-report.zip
```

总控仓按租户将指令版本和终态回执数关联，检查暂停、拒绝、恢复与重试顺序。没有授权现场操作。下一步验证控制进程重启后从记录恢复，缺少终态回执时不得重复执行。

## 重试控制进程中断与恢复

[Ray 子仓 584e55b](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50714817974) 在两个租户的慢调用回执确认前，分别让负责重试授权的子进程写入本地 SQLite 记录后异常退出。新进程拒绝提前恢复和其他租户的回执。驱动核验原调用的终态后，每个租户有两个进程竞争同一次重试授权，只有一个获准。重放回执无法再次取得授权。

[重启候选](examples/restart-candidate.json)沿用 40 次工具调用预算，包含 8 次超时调用和 8 次重试。带归档检查时，总控逐租户核对中断记录、授权结果、暂停顺序和实际执行次数。默认锁和上轮候选保持可用。

```sh
python3 -B control.py --restart
python3 -B control.py --restart --archive /path/to/restart-cpu-report.zip
```

本轮只中断重试授权进程，Ray 驱动、Actor 和所在主机持续运行。若授权已消耗但派发结果丢失，当前实现保持阻塞。下一步验证能否结合执行端记录区分已执行、未执行与结果未知，避免重复调用。合成证据不计入战略奖惩。

## 授权后丢失派发请求或执行回执

[Ray 子仓 d3065c3](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50717814505) 在驱动端分别模拟两种丢失。红租户没有发出重试请求。执行端确认未开始，先使旧凭据失效，再按原任务票据补发。蓝租户的重试已经完成，驱动丢弃首次返回的结果后，从原 Actor 取回回执并复核。两种情况下，每个重试组只启动一次，跨租户查询和旧凭据均被拒绝。

[派发恢复候选](examples/delivery-candidate.json)仍使用 40 次工具调用，含 8 次超时调用及 8 次重试。带归档复核时，逐租户核对授权任务、执行前后计数、终态与原租约。原组合与上一轮候选均可复测。

```sh
python3 -B control.py --delivery
python3 -B control.py --delivery --archive /path/to/delivery-cpu-report.zip
```

本轮使用单机双容器和只读合成工具，执行记录仅保存在存活的 Actor 内。已开始但缺少回执时停止自动补发。尚未验证真实网络分区、Actor 丢失后的恢复或外部操作的幂等性。下一步验证执行端更换时如何保留可核对的结果并隔离旧执行者。战略审核仍待独立证据。

## 执行进程退出后的回执核对与接管

[Ray 子仓 c802d45](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50721127905) 让红租户在完成第二组任务并把回执交给独立 Actor 后退出，驱动未直接收到执行结果。驱动按原租约封存并核验回执，再分配新的执行者。若原结果无法确认，自动接管停止。

[接管候选](examples/handoff-candidate.json)只给新执行者分配剩余两组任务和新凭据，拒绝已完成任务重放及旧凭据派发。总控按执行者身份检查交接前后每次调用的归属，核对后续 8 次工具调用、对端租户进度和资源归还。双租户预算仍为 40 次调用。

```sh
python3 -B control.py --handoff
python3 -B control.py --handoff --archive /path/to/handoff-cpu-report.zip
```

测试覆盖单机双容器内单个 Ray 执行进程受控退出，依赖驱动和回执托管进程持续运行。尚未覆盖主机中断和 NPU，未提升默认组合。下一步将恢复核对延伸至采样轨迹进入训练更新的环节，检查丢失确认时同一批次是否会重复更新。

## 训练更新确认丢失与重复投递

[Ray 子仓 8708e5a](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50724670923) 在第 1、8、16 批合成轨迹更新完成后，主动丢弃训练端返回值。驱动按采样端给出的轨迹摘要、任务票据和工具回执摘要找回更新结果。未知结果停止同步。只有核对成功后，才注入同一批轨迹的重复投递。

[训练确认候选](examples/ack-candidate.json)在模型版本 2、9、17 分别拒绝了无关摘要查询和重复更新。带归档复核时，总控将三个回执中的参数与 Adam 状态摘要同独立对照路径逐项关联，并核对 16 批轨迹及 18 个检查点。默认锁及上轮接管候选保持可用。

```sh
python3 -B control.py --ack
python3 -B control.py --ack --archive /path/to/ack-cpu-report.zip
```

训练端只在内存中保留当前授权下最近一次成功更新的回执。此次单机双容器 CPU 验证依赖训练进程存活，未覆盖进程重启或完整外部 AgentRL。下一步验证训练端更换后能否从同一检查点恢复模型、优化器和更新记录，继续训练并核对后续结果。合成回归不计入战略奖惩。

## 训练进程替换与断点续训

[Ray 子仓 a9fd119](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50728309395) 在第 8 批更新确认后、权重同步前终止原训练 Actor。驱动在内存中保存版本 9 的检查点。新 Actor 恢复两条训练路径的模型参数、Adam 状态与最近一次更新回执，拒绝重复投递的第 8 批，再执行后 8 批直至版本 17。

[续训候选](examples/resume-candidate.json)按前后 8 批的执行者身份核对交接点，检查恢复版本、轨迹摘要、模型参数和优化器状态与更新回执一致。原有默认锁和训练确认候选保持可用。总控仓不保存检查点或原始轨迹。

```sh
python3 -B control.py --resume
python3 -B control.py --resume --archive /path/to/resume-cpu-report.zip
```

本地测试逐步比较中断续训与连续训练。GitHub 单机双容器 CPU 测试核对两条恢复路径，依赖驱动与采样进程存活。未测试未确认更新时崩溃、主机故障或 NPU。下一步验证检查点与模型更新确认的先后关系，避免在交接时漏掉已确认批次或重复发布旧权重。

## 训练端在确认前退出与采样端权重发布

[Ray 子仓 11b26d9](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50731747966) 将故障提前到第 8 批完成更新、检查点交给独立 Actor 后，训练进程尚未向驱动返回确认时。驱动封存原记录并核对任务票据和轨迹摘要，新进程恢复版本 9。缺少匹配记录时停止发布。

[权重发布候选](examples/publication-candidate.json)先确认采样端仍持有版本 8，再切换发布者。采样端拒绝使用旧身份标记的版本 9，接受新发布者的权重一次，并拒绝重复发布。带归档复核时，总控按训练进程身份、恢复回执和两个相邻检查点的摘要核对结果。

```sh
python3 -B control.py --publication
python3 -B control.py --publication --archive /path/to/publication-cpu-report.zip
```

本轮限于受信任的单机双容器 CPU 合成环境，身份标记仅用于路由。驱动、采样器和临时托管进程持续存活，尚未覆盖检查点交付前崩溃或主机故障。保留上轮候选和默认锁。后续用独立合成负载复测受保护任务调度，同时核对恢复过程中的工具与重试成本。

## 组合服务调度反例

[Ray 子仓 808ec2f](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50735544419) 在四张新合成表上复测调度。沿用同一模型与留出指令，改变数据、到达顺序、超时分布和服务组合。每个窗口有四项服务，其中一项受保护。每项都要完成两组共八次调用才算成功。任一窗口的受保护服务数或完成总数下降，拒绝候选。

| 策略 | 调用 | 超时 | 重试 | 未尝试 | 合格调用 | 完整服务 | 受保护服务 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 先重试 | 144 | 64 | 44 | 28 | 80 | 6/16 | 2/4 |
| 受保护任务优先 | 144 | 60 | 20 | 4 | 84 | 7/16 | 3/4 |

[组合服务候选](examples/services-candidate.json)保留拒绝结论。第 13 张表中，受保护服务的第 2 组两次超时后已无法完成，候选仍为配对的第 7 组花费两次派发机会。第 0、5 组没有等到重试，两个原本可完成的服务都未完成。该窗口从 2 项降到 0 项。总控独立重建队列与配对，逐次核对成本及结论。

```sh
python3 -B control.py --services
python3 -B control.py --services --archive /path/to/services-cpu-report.zip
```

上述组号从 0 开始。合成服务仅用于调度回归，战略层保持待审。下一步按已知执行结果判断配对服务能否完成，禁止调度器读取未来故障，保留本反例并另设未见窗口复测。

## 依赖关系与剩余预算对调度的影响

[Ray 子仓 c61435c](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50739240521) 保留原受保护优先策略的失败样例，另测新候选。调度器只依据已收到的执行结果、待处理任务和剩余派发次数判断配对服务是否仍可完成。优先保障仍有机会完成的受保护服务，再处理其他可完成的服务。没有可完成的配对时，单项调用仍单独计分。

先回放第 13 张表。第 2 组第二次失败后，新候选转向其他可完成的服务，恢复到基线的 2 项。再对第 14 至 17 张新表单独计数。下表不含已知反例。

| 策略 | 调用 | 超时 | 重试 | 未尝试 | 合格调用 | 完整服务 | 受保护服务 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 先重试 | 144 | 64 | 40 | 24 | 80 | 5/16 | 2/4 |
| 考虑依赖与预算 | 144 | 60 | 44 | 28 | 84 | 7/16 | 3/4 |

[依赖调度候选](examples/dependencies-candidate.json)的完整服务数在四个新窗口中两次提高、两次持平。重试与未尝试的调用各增加 4 次。结论为继续复测，战略层待审，默认组合不变。

```sh
python3 -B control.py --dependencies
python3 -B control.py --dependencies --archive /path/to/dependencies-cpu-report.zip
```

合成试验复用模型输出，新表改变工具操作数、配对、顺序和故障。后续测试租户配额与有限重试同时生效时的服务完成率和等待成本。

## 双租户配额与等待成本

[Ray 子仓 8c3a62a](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50744082383) 在同一个串行工具 Actor 上比较两种派发顺序。每个窗口给每个租户四组额度，每组四次调用，重试最多一组且计入额度。执行端检查任务归属、输入摘要、尝试序号和余额。四个窗口轮换先手租户，组内都使用依赖调度。

| 指标 | 先用完一个租户的额度 | 轮流派发 |
| --- | ---: | ---: |
| 总工具调用 | 128 | 128 |
| 超时调用 | 52 | 52 |
| 重试调用 | 28 | 28 |
| 完整服务 | 7 | 7 |
| 单租户最多连续等待的派发次数 | 4 | 1 |
| 单租户累计等待的派发次数 | 8 | 14 |

[配额候选](examples/quota-candidate.json)仅在租户还有余额时计入对端派发。轮流派发缩短了最长连续等待，但更多次穿插等待，两个租户累计等待次数都上升。归档复核按逐批租约时长另算等待期间的对端执行时间，不据此推断端到端延迟。每个租户逐窗口核对完整服务与受保护服务，结论为继续复测，默认组合不变。

```sh
python3 -B control.py --quota
python3 -B control.py --quota --archive /path/to/quota-cpu-report.zip
```

本轮是应用层配额试验，共享执行进程，不代表客户环境的租户隔离。下一步验证调度与沙箱租约的衔接，在执行中断时核对已消耗额度、释放与回收。

## 工具执行进程的租约与回收

[Ray 子仓 86d0a6c](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50747257258) 将双租户配额试验中的每一组工具调用放入独立子进程。Harness 在启动前扣减额度，限制子进程的 CPU 时间、普通文件写入和输入大小。工具执行后，父进程等待子进程退出，清理临时目录，核验回执，再决定是否允许重试。

[进程租约候选](examples/sandbox-candidate.json)覆盖 64 组执行，其中 38 组正常退出，26 组在写出结果后的等待阶段被中断。超时组保留成本且不给成功分。两种策略合计 256 次工具调用，已含 14 组重试，结束时活跃租约为零。带归档复核时，总控按顺序核对每一组的租户、尝试、扣费、退出状态和回收记录。默认组合保持不变。

```sh
python3 -B control.py --sandbox
python3 -B control.py --sandbox --archive /path/to/sandbox-cpu-report.zip
```

这次 Ray 子仓试验只覆盖同一 CPU 工作容器中的子进程回收。[后续单订单](docs/operator-entry.md)另行验证了非特权容器内的 QEMU Linux 客体执行固定工具并关机。每租户生产隔离、不受信任程序和宿主故障后的独立回收仍待验收。

## 运行中采集沙箱指标

[Ray 子仓 a32f35c](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50756951008) 在 CPU 工作容器内用 Prometheus Python 客户端临时开放回环地址的 `/metrics`。在启动时、每个窗口首笔租约执行期间、每个窗口回收后分别读取一次。探针时间计入租约耗时，不据此比较跨轮性能。运行结束关闭监听端口。

[遥测候选](examples/telemetry-candidate.json)仅保存汇总。带归档时，总控从已核对的租约独立重建 17 次采集的预期值。在途任务已扣费，尚不能记作已回收。末次四项计数依次为 256 次计费调用、其中 56 次重试调用、64 组回收、其中 26 组中断。缺帧、时间倒退、跨租户错记或在途计数不符均拒绝。默认组合不变。

```sh
python3 -B control.py --telemetry
python3 -B control.py --telemetry --archive /path/to/telemetry-cpu-report.zip
```

上述历史实验只验证同一容器内的 HTTP 拉取。后续隔离环境已通过 Prometheus 和 Grafana 服务联调，未验证 NPU 实机监控。下一步由独立采集进程观察执行者退出，区分采集失联、租约未归还和业务失败，缺观测时禁止自动扩容。

## 可单独复跑的服务演练

[企业助手换版、租户中断与对账](docs/operator-scope.md)使用[两项并行作业](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/workflows/service-drills.yml)。不同场景的成功记录各自保留，不能替代相同运行环境下的端到端证据。晚高峰最新版本要求额外核对预授权、撤权、旧观测三个场景，历史版回执请使用对应提交的复核器。

[恢复校验与订单冲正](docs/order-serving.md)已对同一原始回执做 Python 3.9、3.12 局部交叉回归。仅覆盖订单余额与租约计量测试，完整离线套件在 Python 3.12 上运行。
