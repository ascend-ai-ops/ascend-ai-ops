# Prometheus 与 Grafana 服务联调

## 单订单交付历史快照

**[值班交接单](../docs/duty-handoff.md)**　[历史监控交接 52468640903-1](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52468640903) 已通过。只核对[合成订单 52459599721-1](../docs/operator-entry.md#订单-52459599721-的三类交付)，未重训或新增计费。查询时间只代表后台取数时刻。未验浏览器渲染、现场监控或客户签收。

### 单笔值班交接与独立复查

[作业 162314698962](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52468640903/job/162314698962) 使用[提交 95849dc](https://github.com/ascend-ai-ops/ascend-ai-ops/commit/95849dcfa387ff38c2e9c7ee042d09c62c7ca554) 的[手动工作流](../.github/workflows/order-history.yml)。以下是该次实测的交接顺序。

1. [入口](../order_history.py)按[清单](../examples/order-52459599721/verified.json)核对四份原件，由 `5e70cd3` 的 `verify` 复算一次。同一结果交给[意见核对](../examples/opinion-52459599721.json)与 textfile 生成。
2. [隔离服务](order-history.sh)仅用回环地址。node_exporter 1.9.1 按写入者 UID/GID 只读挂载专目录（目录 `0700`，文件 `0640`）。[Prometheus 3.5.0](order-history.yml) 抓取唯一目标 `archive-52459599721-1`，`up=1`、`node_textfile_scrape_error=0`。66 条快照序列含 1 条数量声明。
3. [查询程序](order_history_live.py)从 Grafana 12.1.0 回读导入的[看板](order-history.json)，经 `ops-prom` 代理按同一时间执行 16 条面板查询。65 条业务读数的来源、标签、数值与 Prometheus 及本单固定事实一致。

**制品归属**　总控已独立核验 ZIP、JSON 与复算结果。[来源清单](../examples/handoff-52468640903/verified.json)记录制品 `duty-52459599721-1`（ID `18121578645`）的 ZIP 摘要及文件摘要。制品只保留 1 天，仓内单独保存 [7,796 字节的原始 JSON](../examples/handoff-52468640903/order-history.json)。在仓根核对文件即可，无需切换版本、重跑原单或启动服务。

```sh
shasum -a 256 examples/handoff-52468640903/order-history.json
```

文件 SHA-256 应为 `b9e8107c182e56dc4a64347b99cf537d45618325d317e50319d16228cf89062a`。与 Actions 摘要核对后，按以下字段追溯。

| 归档字段 | 如何解读 |
| --- | --- |
| `handoff_run`、`handoff_revision` | 历史交接的运行与提交。原单版本和清单摘要另见 `review.binding`，四份原件摘要见 `original_sha256`。 |
| `opinion_file_sha256`、`review.opinion_sha256` | 分别核对意见文件原字节和规范化 JSON，均不认证作者。 |
| `monitoring.scrape.readings_sha256` | 直接读取 Prometheus 后计算。按 `monitoring.panels` 的指标名映射到读数，按键排序、紧凑 JSON 编码后可核对同一摘要。第 3 面板的动作、责任域属于同一条只读序列。 |
| `review.closeout`、`provider_due` | 第 12 面板中接收方、外部账单均为 `-1`（未知），提供方待核。三类应付额均为 `null`。缺项、重复、串单或读数不符均拒收。 |

<details>
<summary>单独生成历史快照的技术说明</summary>

默认来源为 `52459599721-1`。早期 [52450972517-1](../docs/operator-entry.md#按原版本复算-52450972517) 使用 `examples/order-52450972517`，仅有 54 条序列，未采集轨迹。完整旧快照的轨迹面板显示“未采集”（`-2`）。本次后台交接仅覆盖新单。历史快照不可跨抓取累加。

```sh
TEXTFILE_DIR=$(mktemp -d)
python3 -B operator_entry.py snapshot examples/order-52459599721 "$TEXTFILE_DIR" &&
  cat "$TEXTFILE_DIR/ascend_ops_order_history.prom"
```

命令先撤下同名旧快照，按[清单摘要白名单](../operator_entry.py)选定运行与完整提交（新单 `5e70cd3`，旧单 `096d10d`），核对四份原件摘要。原版 `verify` 逐字节复算交付与决策，战略审核无否决或缺证、局部任务与时钟一致后才原子发布文件（`0640`）。缺件、混单或拒收均非零退出。只在执行时核验文件，不监听目录，不运行模型或启动服务。

已有 node_exporter 的 `--collector.textfile.directory` 须指向该目录，采集进程需有读权限。Prometheus 只抓取一处该快照，目标使用不含地址的固定别名，过滤采集器自带的文件路径元数据。Grafana 导入[交付历史模板](order-history.json)，沿用数据源 `ops-prom`。无需启动下方的窗口演练。

面板即时查询要求唯一的 `ascend_ops_order_history_verified_series`、同一目标的序列数与快照声明相符、`up=1` 且 `node_textfile_scrape_error=0`。撤下文件在下次抓取反映，缺失或不完整时显示未知（`-1`），数据源错误须另查。采集时间不代表现场时钟。

</details>

## 共享 CPU 下的候选复核

[六个 Grafana 面板](sharing.json)按执行机和调度配置展示按时交付、重点交付、训练步数、推理线程等待、出现限流的窗口和全部检查通过的窗口。采集使用[专用 Prometheus 配置](sharing.yml)。每个点对应一次已完成的实验汇总。查询链路为真实服务，历史负载以[两轮 CPU 记录](../docs/cpu-sharing.md)回放，资源池历史和授权事件为实验输入。

[第一轮](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/51456417795)经 Grafana 数据源代理读取原始序列，逐个执行面板查询。核对 24 个阶段和 8 个独立只读进程。缺少训练步数、过期数据、重复序号、可用带宽变化、导出端 503、人工接管、撤权和关闭都要求退出。要重新启动，须连续两次取得完整且新鲜的授权数据。[原始回执](../examples/watch-51456417795.json)记录查询、进程标识与退出结果。

[第二轮](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/51457382812)在复测失败后引入独立审核结果。[30 阶段记录](../examples/watch-51457382812.json)中，第 9 个只读进程在收到复测否决时退出，随后两次首轮数据回放均未重新开启它。该次作业在开始记录前出现过一次连接中断。后续先完成证据复算再监听端口，导出端处理请求出现异常时整轮作业失败。只读进程执行的是原始证据复算。该实验没有修改生产业务、模型副本或调度权限。该轮的否决仅保存在控制器内存。

[后续主备与换机演练](../docs/sharing-control.md)在主控制器提交否决后中断进程。备用控制器在观测中断期间接替，要求第九个读取进程退出。新执行机用独立作业回执恢复，重放两次旧结果仍不发放凭据。两份本地记录同时回退、跨站双主与真实业务解禁仍待验证。

[工作流](../.github/workflows/sharing-watch.yml) · [审核程序](../sharing_watch_review.py)

[监控进程中断演练](../docs/outage.md)分别核对 Grafana 暂停、Prometheus 退出、导出端返回 503 和迟到的健康答复。主监控没有应答时保留未知状态，避免将无数据转换成零负载。

[工单接收与计量](recipient.json)通过 [recipient 工作流](../.github/workflows/recipient.yml) 复核十二个阶段。新旧接收端证据、获批补发、已入账争议单分别统计。工单侧不可达和监控抓取失败是两种独立状态。详见[恢复演练](../docs/recipient.md)。

[交付与确认监控](service-confirmation.json)增加了待核对记录、误重发或计费、数量不平三类告警。18 项面板的前 12 项来自开发轮，后 6 项来自进程退出演练。运行 [handoff-monitor](../.github/workflows/handoff-monitor.yml) 可复测。[验收说明](../docs/confirmation.md)列出七个阶段及口径。

[实时准入联调](../docs/dispatch-evidence.md)通过 Grafana 代理查询 Prometheus 的抓取状态与五项窗口读数。用 [delivery_gate.sh](../delivery_gate.sh) 共享隔离回环环境。现场信号只控制回执派发，不能扩大模型或租户权限。后续双账本面板回放单独验收。

[双账本确认面板](delivery-proof.json)使用 Prometheus 数据源 `ops-prom`。在仓库根目录运行 `python3 -B handoff_metrics.py --confirmed` 和 `GITHUB_STEP_SUMMARY=/dev/null bash observability/handoff.sh --confirmed`。第 10 至 12 个面板分别为独立线程处理批次、按时完成计量确认和源端已确认计量。[实测记录](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/51385129963)的六阶段序列数为 `[144, 143, 144, 144, 0, 144]`。离线复核可运行 `python3 -B -m unittest test_proof_watch`。详见[交付与记账边界](../docs/delivery-pressure.md)。

[换版交付监控](../docs/delivery-handoff.md)使用[九个面板](handoff.json)分开核对按时服务与补做。离线执行 `python3 -B -c 'from handoff_panel_review import archived; print(archived()[1])'`，预期为 `[36, 35, 36, 0, 36]`。启动临时容器前先在仓库根目录执行 `python3 -B handoff_metrics.py`，再运行 `GITHUB_STEP_SUMMARY=/dev/null bash observability/handoff.sh`。

[Prometheus 开发仓](https://github.com/ascend-ai-ops/prometheus) · [Grafana 开发仓](https://github.com/ascend-ai-ops/grafana) · [GitHub 联调记录](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/51026829410)

在仓库根目录运行 `GITHUB_STEP_SUMMARY=/dev/null bash observability/live.sh`。三个临时容器只共享回环网络，不发布宿主机端口。运行使用 Prometheus v3.5.0、Grafana 12.1.0 发布镜像，未从开发仓构建。两个组织 fork 供源码改造，官方上游提交仍由版本清单管理。

[回放器](live.py)按租户和调度策略还原 Ray 实验末态计数，核对合计 256、56、64、26。Prometheus 定期抓取并执行规则。Grafana 导入原仪表盘，经数据源代理执行六个面板的查询。验证覆盖 16 条计数正常、缺 1 条并触发告警、HTTP 503 导致 up=0、恢复为 16 条且告警解除。没有数据不能解释为空闲。暂未验证浏览器视觉呈现、外部通知或持续采集现场 Ray 流量。

## CPU 配额实验的监控模板

较早的 [Ray 子仓采集器](https://github.com/ascend-ai-ops/ray-ascend/blob/575285d49b34813d0bc0cb4820951a8e07fd59d9/ci/cpu_metrics.py) 在工作容器的 `127.0.0.1` 上随机选端口，由实验进程自行读取 `/metrics`，结束即关闭。Ray 进程没有常驻外部端点。

四个 `ascend_ops_quota_*_total` 计数器按 `arm=burst|alternate` 和 `tenant=red|blue` 分组。扣账与重试按指令计，回收和中断按租约计，每组四条指令。无业务标签的 `ascend_ops_quota_active_leases` 表示当前进程是否持有在途租约。[合成实验摘要](../examples/batching-candidate.json) 记录 17 次自采、8 次在途，最终累计扣账 256 条，包含 56 条重试，共回收 64 组，其中 26 组受控中断。进程重启会重置计数。汇总值不能还原历史曲线，也不能证明具体节点已释放。

## 验证与接入边界

1. 运行 `python3 -B -m unittest -v test_observability`，用标准库检查指标名、标签、规则和摘要。规则采用 JSON 形式的 YAML。这一步不执行 PromQL 或导入仪表盘。
2. 后续试点须先在授权网络中提供可抓取的稳定目标。若保留回环监听，采集器需共享网络命名空间并获取实际端口。按 [Prometheus 抓取目标](https://prometheus.io/docs/concepts/jobs_instances/) 配置独立作业 `ascend-ops-cpu`，每个实例对应一个执行进程。勿将工作容器端口暴露到公网。外部定时抓取仍可能漏掉短作业。
3. 在试点环境用 `promtool check rules observability/prometheus.rules.yml` 做语法检查，按 [规则文档](https://prometheus.io/docs/prometheus/latest/configuration/recording_rules/) 加入 `rule_files`。规则逐实例检查四种计数器的 16 个标签组合和一条在途量。仅在抓取成功但预期序列不完整时提醒。`up` 由 Prometheus 生成，值为 0 表示抓取失败。目标已消失时可能完全无数据，不能推断空闲。
4. 在 [Grafana 导入页](https://grafana.com/docs/grafana/latest/visualizations/dashboards/build-dashboards/import-dashboards/) 选择 `grafana.json` 并绑定 Prometheus 数据源。六个面板直接读取抓取结果，不依赖记录规则。待独立验证断连、缺序列和重启后再评估接入范围。模板不触发调度动作。

## 两个容器之间的采集与准入验证

[Ray 双节点试验](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50817213597)使用同一台 CPU 主机的内部 Docker 网络。工作容器把同一份 Prometheus 注册表提供给工作进程和头节点。头节点在每个配额窗口之间读取指标，不对宿主机发布端口。采集发生在计时区间外，不能从这组数据推导实际吞吐收益。

1. 初始读数和八个窗口收尾读数分别与工作进程的稳定快照比较。每次准入仅允许开启一个窗口，超过五秒即失效。
2. 第四个窗口结束后仅关闭跨容器监听端口，验证新窗口被拒绝。恢复端口后，首次读数仍不足以放行，连续两次与原租约计数一致才继续。最后关闭采集端口，再次确认连接被拒绝。超时及格式错误会使实验失败。
3. 总控按 64 条租约逐项复算工作进程的 17 帧，再核对头节点的 13 次采集。11 次匹配、2 次连接被拒绝。三次暂缓包括收尾检查，不能计为三次业务故障。两端时钟独立，只在各自序列内检查时间递增。

运行 python3 -B control.py --peer 检查脱敏摘要。有对应归档时追加 --archive 路径复算原始证据。当前验证覆盖事件触发的采集、连接中断和受控恢复。尚未验证跨物理机常驻部署。

## 检查点路径与跨域余量

[路径仪表盘](paths.json)提供抓取可达性、各对象健康度、观测年龄和分单位余量表。合成站点只有一个采集目标。两条路径使用不同网口，共用计算槽、控制器、卷、挂载和元数据服务。[采集演练](path_live.py)通过 Grafana 数据源代理从 Prometheus 读取同一查询时刻的序列。身份、授权、资源种类和保留量由本地配置提供，指标没有授予权限的能力。

| 合成输入 | 调度结果 | 原因 |
| --- | --- | --- |
| 开始观测、恢复首帧 | 东侧路径允许调度，余量 3 流 | 只有一个观测，不能提出试验 |
| 两次观测一致 | 东侧路径可提隔离试验 | 两条路径的对象均健康，保留量扣除后仍有余量 |
| 东侧网口失效 | 改选西侧路径，余量 2 流 | 西侧不依赖东侧网口 |
| 控制器重建、卷或 inode 只剩保留量 | 两路暂停 | 共享对象已无可分配余量 |
| 元数据观测超龄、挂载指标缺失、抓取返回 503 | 两路暂停 | 缺失和不可用都不能推断为空闲 |

[历史判定器](paths.py)要求帧号连续、两次读取间隔不超过 5 秒、各对象报告年龄不超过 15 秒、两次容量相同，并且选中路径至少还有两流余量。重复或倒序帧触发暂停。缺帧、长间隔、授权变化和余量变化均不能沿用旧的稳定判断。阈值是仅用于本实验的假设。进程内历史只对应一个采集会话，重启后需要重新建立基线，跨站点时钟、数据源证明和连续稳定时长待检验。

[第一次联调](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/51275139940)由脚本注入稳定标志。[第二次联调](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/51275937813/job/158391700602)从独立的初始帧开始自行判定。11 帧中 6 帧暂停、3 帧仅调度、2 帧可提试验，所有设备写入关闭。运行 `python3 -B -m unittest test_path_metrics test_path_archive`，可从[原始查询结果](../examples/pathtrace-51275937813.json)重放，再用[独立复核器](../path_review.py)检查观测、面板序列数、决策与时序。此处真实运行了监控服务。网口状态、资源容量、观测年龄和故障为合成输入，未测实际存储重建、带宽、客户资产或网元配置。
