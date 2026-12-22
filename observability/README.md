# Prometheus 与 Grafana 服务联调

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
