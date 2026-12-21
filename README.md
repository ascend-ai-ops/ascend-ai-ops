# Ascend AI Ops · 多仓总控 / Meta-Repo

[全部仓库](#全部仓库) · [团队仓](#团队仓) · [运行管理](#运行管理) · [训推与算子优化](#训推与算子优化) · [总架构图](docs/overview.png)

客户先确定不可突破的原则、目标和管理权限。引擎、训练、网络、调度和隔离层各自提出方案，控制面比较同预算的整体效果，并把反馈交给独立审核与双层 RSI。故障恢复属于运行保障。当前实现边界为 CPU 局部验证与合成方案筛选。

[整体架构与分域决策](docs/global-ops.md) · [90 天及全年计划](docs/AI-Ops.md) · [首版两片逐章审计](docs/video-gap.md) · [软件栈](docs/ascend-stack.pdf) · [CPU 基线](platform.lock.json)

<!-- repository-map -->
## 全部仓库

本仓是项目总入口，关联 **10 个团队仓** 和 **34 个公共上游**。仓名直达项目，短提交号指向复测基点。标注团队权限的仓库对未授权访客可能显示 404。

### 团队仓

| 仓库 | 职责与验证范围 | 基点 |
|---|---|---|
| [ray-ascend](https://github.com/lsjfy-open-com/ray-ascend) | 调度与设备适配 · 团队权限，CPU 双容器已验证 | [17a9666](https://github.com/lsjfy-open-com/ray-ascend/tree/17a96663801503e9ecc458a6c31462a819ef40d4) |
| [inference-rsi](https://github.com/lsjfy-open-com/inference-rsi) | 跨引擎实验 · 团队权限，暂停 | 历史索引 |
| [RSI-Harness](https://github.com/lsjfy-open-com/RSI-Harness) | 固定模型下的 Harness 训练与评测 · 脚本实验 | [c62a2ee](https://github.com/lsjfy-open-com/RSI-Harness/tree/c62a2eeb615eef61f4b55f13426370a3aa384afe) |
| [RSI-Infra](https://github.com/lsjfy-open-com/RSI-Infra) | 沙箱制品 · Docker 配对验证 | [ab4a9e7](https://github.com/lsjfy-open-com/RSI-Infra/tree/ab4a9e704b10941ab58b7289c2bb5202ae07ff6a) |
| [vllm-ascend](https://github.com/lsjfy-open-com/vllm-ascend) | 昇腾引擎 · 团队 fork，已核源码 | [6fd6ea1](https://github.com/lsjfy-open-com/vllm-ascend/tree/6fd6ea161b904ee4b379f6a18bc29d3e076cf25a) |
| [vllm-ascend-dispatch-ab](https://github.com/lsjfy-open-com/vllm-ascend-dispatch-ab) | 图下发实验 · 旧样例版本不匹配 | [bc2f051](https://github.com/lsjfy-open-com/vllm-ascend-dispatch-ab/tree/bc2f051b79034da94a8a7554731bc61d982ecd8b) |
| [hif4-nvfp4](https://github.com/lsjfy-open-com/hif4-nvfp4) | 低精度计算 · 量化研究 | [7de4d37](https://github.com/lsjfy-open-com/hif4-nvfp4/tree/7de4d376be1ad0141662af1404f4b6542c3634c4) |
| [ub-p2p-model-distribution-study](https://github.com/lsjfy-open-com/ub-p2p-model-distribution-study) | 模型分发 · 互联与带宽研究 | [f7e6f28](https://github.com/lsjfy-open-com/ub-p2p-model-distribution-study/tree/f7e6f284fc07aef838abc97427a5f738358f9f20) |
| [K8S_Keycloak_DCPE_ShardingSphere](https://github.com/lsjfy-open-com/K8S_Keycloak_DCPE_ShardingSphere) | 多租户 · 部署方案参考 | [82124d1](https://github.com/lsjfy-open-com/K8S_Keycloak_DCPE_ShardingSphere/tree/82124d18aee78a2cec609983278c7520007bf921) |
| [AI-guardrail-web](https://github.com/lsjfy-open-com/AI-guardrail-web) | 容器镜像 · 构建参考 | [3b6d175](https://github.com/lsjfy-open-com/AI-guardrail-web/tree/3b6d175fa59bdd9a15b60180f19900f12ce4984a) |

### 运行管理

| 领域 | 公共上游 |
|---|---|
| 指标、日志与告警 | [prometheus/node_exporter](https://github.com/prometheus/node_exporter) · [prometheus/prometheus](https://github.com/prometheus/prometheus) · [prometheus/alertmanager](https://github.com/prometheus/alertmanager) · [grafana/grafana](https://github.com/grafana/grafana) · [grafana/loki](https://github.com/grafana/loki) · [open-telemetry/opentelemetry-collector-contrib](https://github.com/open-telemetry/opentelemetry-collector-contrib) · [google/cadvisor](https://github.com/google/cadvisor) |
| 异构设备监控 | [NVIDIA/dcgm-exporter](https://github.com/NVIDIA/dcgm-exporter) · [ROCm/device-metrics-exporter](https://github.com/ROCm/device-metrics-exporter) · [Ascend/mind-cluster](https://github.com/Ascend/mind-cluster) |
| 编排与隔离 | [kubernetes/kubernetes](https://github.com/kubernetes/kubernetes) · [containerd/containerd](https://github.com/containerd/containerd) · [kubevirt/kubevirt](https://github.com/kubevirt/kubevirt) · [firecracker-microvm/firecracker](https://github.com/firecracker-microvm/firecracker) |
| 分布式调度 | [ray-project/ray](https://github.com/ray-project/ray) · [kuberay-project/kuberay](https://github.com/kuberay-project/kuberay) · [Ascend/ray-ascend](https://github.com/Ascend/ray-ascend) |

### 训推与算子优化

| 领域 | 公共上游 |
|---|---|
| 推理与缓存 | [vllm-project/vllm](https://github.com/vllm-project/vllm) · [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) · [sgl-project/sglang](https://github.com/sgl-project/sglang) · [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake) · [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) |
| 训练与智能体 | [Ascend/MindSpeed-RL](https://github.com/Ascend/MindSpeed-RL) · [verl-project/verl](https://github.com/verl-project/verl) · [microsoft/agent-lightning](https://github.com/microsoft/agent-lightning) |
| 张量框架与编译 | [pytorch/pytorch](https://github.com/pytorch/pytorch) · [Ascend/pytorch](https://github.com/Ascend/pytorch) · [triton-lang/triton](https://github.com/triton-lang/triton) · [Ascend/triton-ascend](https://github.com/Ascend/triton-ascend) |
| 算子与内核 | [sgl-project/sgl-kernel-npu](https://github.com/sgl-project/sgl-kernel-npu) · [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) · [ROCm/aiter](https://github.com/ROCm/aiter) · [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) · [uxlfoundation/oneDNN](https://github.com/uxlfoundation/oneDNN) |

公共仓按提交跟踪，部署兼容性需另行验收。[公共仓版本与复测路线](docs/upstreams.md) · [团队版本与证据](docs/repositories.md) · [全部工作流](https://github.com/lsjfy-open-com/ascend-ai-ops/actions)

<!-- /repository-map -->

## 目标架构

![全域管理与联合提效](docs/overview.png)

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

## 跨容器监控与调度准入

[Ray 65f067e](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50817213597) 在八个配额窗口之间验证采集中断和恢复。[独立复核](observability/README.md)按租户核对头节点观测、工作节点采集与沙箱租约。运行 python3 -B control.py --peer 检查[脱敏摘要](examples/peer-candidate.json)。这是单机双容器候选，默认 CPU 版本不变。

## 从微型模型到全局决策

[Ray 575285d](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50803907225) 对同一微型模型版本、同一个采样 Actor 和 32 个留出请求比较批量 4 和 16。两轮预热、四轮交替测量全部与全批输出摘要一致。每轮模型前向次数从 16 次变为 4 次。两次计时样本无法支持线上提速承诺。总控复核[脱敏候选](examples/batching-candidate.json)，不替换基线。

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

[969ad21 的 CPU 报告](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50640730688)验证两个 Ray 节点之间的自研轨迹接口。训练端核对 16 批轨迹和对应的有效工具租约，共 465,332 字节。第一个任务只接受第二次尝试。报告不包含原始轨迹。总控仓校验报告中的批次索引和摘要，不能据此重建原始训练数据。

```sh
python3 -B control.py --candidate
python3 -B control.py --candidate --archive /path/to/candidate-cpu-report.zip
```

[候选组合](examples/trajectory-candidate.json)只在内存中覆盖原组合。省略 --candidate 即核对 17a9666。两轮留出均为 32/32，训练成功数均为 4,746。初始模型摘要一致，监督训练结束时摘要已有差异，早于轨迹传输。保留原基线，待同机同权重复测。未接入真实 AgentRL，未验证昇腾硬件。

## 同机训练对照

[Ray 子仓 cfe6f34](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50650017563) 在一台 CPU 托管机、两个容器内运行。同一训练进程以相同种子独立初始化两个微型 Transformer，各自做监督训练。一条路径读取 Ray 原始对象，另一条读取 JSON 轨迹。每轮使用同一组采样动作与工具回执，权重和 Adam 状态一致才向采样端同步。

```sh
python3 -B control.py --paired
python3 -B control.py --paired --archive /path/to/paired-cpu-report.zip
```

[同机候选](examples/paired-candidate.json)登记初始化、监督训练与 16 次更新共 18 个版本。两条路径的权重摘要逐版一致，17 次优化器状态检查通过，留出 32/32。额外执行一次监督训练与 16 次更新，未增加工具调用。复用同一负载不能作为独立策略复测。旧基线和首个轨迹候选均保留。

仅指定 --paired 时检查摘要，提供归档后逐版复核报告中的双方权重摘要、优化器摘要序列及留出指标。优化器一致性由训练进程在生成报告前检查。跨托管机的监督训练结果仍有差异，原因未确认。下一步用新负载比较优先任务保护与重试策略，不改变本轮战略分数。

## 受保护任务调度

[Ray 子仓 8de7599 的合成对照](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50651750401)在 8 张独立取值的表上复用同一模型的 32 条指令。按预设种子分别排列到达顺序、保护组和故障，交替运行两种队列。每组 4 条，每张表最多执行 9 组。每组最多重试一次，超时也计费。新策略把保护组排在前面，仅对保护组立即重试，其余重试排到队尾。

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

[Ray 子仓 5b0209f](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50705652622) 释放训练 Harness 后，在同一 Ray 节点上分配两个各占一半逻辑容量的 Actor。每个 Actor 只持有自己 16 条合成指令和每次尝试专用的执行凭据。两轮互换快慢角色。每轮一个租户的 750 毫秒模拟调用超过 10 毫秒期限，另一个租户在慢调用结束前完成两组各 4 条指令的 40 毫秒模拟调用。两轮均先等超时任务结束，再重试并核验归还。

[双租户候选](examples/tenants-candidate.json)计入 40 次工具调用，其中 8 次超时，8 次重试，最终两租户各计 16 个正确结果。交叉凭据、错误回执及重放各拒绝两次。全流程合计 7,384 次调用。仅验证单机双容器中共享节点的逻辑分权和并发进展，硬件资源隔离、容器逃逸防护、真实多租户吞吐和生产安全均未验收。

```sh
python3 -B control.py --tenants
python3 -B control.py --tenants --archive /path/to/tenants-cpu-report.zip
```

带归档运行时检查租户与工作负载绑定、时限、重试顺序和同节点执行时间的交叠。总控仓只保存摘要，不保存执行凭据和原始轨迹。下一步验证租户中途暂停时的排空、拒绝新任务和独立恢复。

## 租户暂停、排空与恢复

[Ray 子仓 c658a54](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50711891975) 对两个租户轮流注入暂停。慢调用超时后仍占用租约，驱动暂缓恢复并拒绝新任务。只有收到匹配的终态回执、核对结果且收到下一版本恢复指令后才允许重试。另一个租户继续完成两组工具调用。

[恢复候选](examples/drain-candidate.json)沿用相同调用预算。两个租户各完成一次排空与恢复，合计拒绝两次提前恢复及四次派发，忽略四条重复指令和两条旧指令。控制状态在单一测试进程内维护，未验证控制面重启后的持久化恢复。

```sh
python3 -B control.py --drain
python3 -B control.py --drain --archive /path/to/drain-cpu-report.zip
```

总控仓按租户将指令版本和终态回执数关联，检查暂停、拒绝、恢复与重试顺序。没有授权现场操作。下一步验证控制进程重启后从记录恢复，缺少终态回执时不得重复执行。

## 重试控制进程中断与恢复

[Ray 子仓 584e55b](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50714817974) 在两个租户的慢调用回执确认前，分别让负责重试授权的子进程写入本地 SQLite 记录后异常退出。新进程拒绝提前恢复和其他租户的回执。驱动核验原调用的终态后，每个租户有两个进程竞争同一次重试授权，只有一个获准。重放回执无法再次取得授权。

[重启候选](examples/restart-candidate.json)沿用 40 次工具调用预算，包含 8 次超时调用和 8 次重试。带归档检查时，总控逐租户核对中断记录、授权结果、暂停顺序和实际执行次数。默认锁和上轮候选保持可用。

```sh
python3 -B control.py --restart
python3 -B control.py --restart --archive /path/to/restart-cpu-report.zip
```

本轮只中断重试授权进程，Ray 驱动、Actor 和所在主机持续运行。若授权已消耗但派发结果丢失，当前实现保持阻塞。下一步验证能否结合执行端记录区分已执行、未执行与结果未知，避免重复调用。合成证据不计入战略奖惩。

## 授权后丢失派发请求或执行回执

[Ray 子仓 d3065c3](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50717814505) 在驱动端分别模拟两种丢失。红租户没有发出重试请求。执行端确认未开始，先使旧凭据失效，再按原任务票据补发。蓝租户的重试已经完成，驱动丢弃首次返回的结果后，从原 Actor 取回回执并复核。两种情况下，每个重试组只启动一次，跨租户查询和旧凭据均被拒绝。

[派发恢复候选](examples/delivery-candidate.json)仍使用 40 次工具调用，含 8 次超时调用及 8 次重试。带归档复核时，逐租户核对授权任务、执行前后计数、终态与原租约。原组合与上一轮候选均可复测。

```sh
python3 -B control.py --delivery
python3 -B control.py --delivery --archive /path/to/delivery-cpu-report.zip
```

本轮使用单机双容器和只读合成工具，执行记录仅保存在存活的 Actor 内。已开始但缺少回执时停止自动补发。尚未验证真实网络分区、Actor 丢失后的恢复或外部操作的幂等性。下一步验证执行端更换时如何保留可核对的结果并隔离旧执行者。战略审核仍待独立证据。

## 执行进程退出后的回执核对与接管

[Ray 子仓 c802d45](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50721127905) 让红租户在完成第二组任务并把回执交给独立 Actor 后退出，驱动未直接收到执行结果。驱动按原租约封存并核验回执，再分配新的执行者。若原结果无法确认，自动接管停止。

[接管候选](examples/handoff-candidate.json)只给新执行者分配剩余两组任务和新凭据，拒绝已完成任务重放及旧凭据派发。总控按执行者身份检查交接前后每次调用的归属，核对后续 8 次工具调用、对端租户进度和资源归还。双租户预算仍为 40 次调用。

```sh
python3 -B control.py --handoff
python3 -B control.py --handoff --archive /path/to/handoff-cpu-report.zip
```

测试覆盖单机双容器内单个 Ray 执行进程受控退出，依赖驱动和回执托管进程持续运行。尚未覆盖主机中断和 NPU，未提升默认组合。下一步将恢复核对延伸至采样轨迹进入训练更新的环节，检查丢失确认时同一批次是否会重复更新。

## 训练更新确认丢失与重复投递

[Ray 子仓 8708e5a](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50724670923) 在第 1、8、16 批合成轨迹更新完成后，主动丢弃训练端返回值。驱动按采样端给出的轨迹摘要、任务票据和工具回执摘要找回更新结果。未知结果停止同步。只有核对成功后，才注入同一批轨迹的重复投递。

[训练确认候选](examples/ack-candidate.json)在模型版本 2、9、17 分别拒绝了无关摘要查询和重复更新。带归档复核时，总控将三个回执中的参数与 Adam 状态摘要同独立对照路径逐项关联，并核对 16 批轨迹及 18 个检查点。默认锁及上轮接管候选保持可用。

```sh
python3 -B control.py --ack
python3 -B control.py --ack --archive /path/to/ack-cpu-report.zip
```

训练端只在内存中保留当前授权下最近一次成功更新的回执。此次单机双容器 CPU 验证依赖训练进程存活，未覆盖进程重启或完整外部 AgentRL。下一步验证训练端更换后能否从同一检查点恢复模型、优化器和更新记录，继续训练并核对后续结果。合成回归不计入战略奖惩。

## 训练进程替换与断点续训

[Ray 子仓 a9fd119](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50728309395) 在第 8 批更新确认后、权重同步前终止原训练 Actor。驱动在内存中保存版本 9 的检查点。新 Actor 恢复两条训练路径的模型参数、Adam 状态与最近一次更新回执，拒绝重复投递的第 8 批，再执行后 8 批直至版本 17。

[续训候选](examples/resume-candidate.json)按前后 8 批的执行者身份核对交接点，检查恢复版本、轨迹摘要、模型参数和优化器状态与更新回执一致。原有默认锁和训练确认候选保持可用。总控仓不保存检查点或原始轨迹。

```sh
python3 -B control.py --resume
python3 -B control.py --resume --archive /path/to/resume-cpu-report.zip
```

本地测试逐步比较中断续训与连续训练。GitHub 单机双容器 CPU 测试核对两条恢复路径，依赖驱动与采样进程存活。未测试未确认更新时崩溃、主机故障或 NPU。下一步验证检查点与模型更新确认的先后关系，避免在交接时漏掉已确认批次或重复发布旧权重。

## 训练端在确认前退出与采样端权重发布

[Ray 子仓 11b26d9](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50731747966) 将故障提前到第 8 批完成更新、检查点交给独立 Actor 后，训练进程尚未向驱动返回确认时。驱动封存原记录并核对任务票据和轨迹摘要，新进程恢复版本 9。缺少匹配记录时停止发布。

[权重发布候选](examples/publication-candidate.json)先确认采样端仍持有版本 8，再切换发布者。采样端拒绝使用旧身份标记的版本 9，接受新发布者的权重一次，并拒绝重复发布。带归档复核时，总控按训练进程身份、恢复回执和两个相邻检查点的摘要核对结果。

```sh
python3 -B control.py --publication
python3 -B control.py --publication --archive /path/to/publication-cpu-report.zip
```

本轮限于受信任的单机双容器 CPU 合成环境，身份标记仅用于路由。驱动、采样器和临时托管进程持续存活，尚未覆盖检查点交付前崩溃或主机故障。保留上轮候选和默认锁。后续用独立合成负载复测受保护任务调度，同时核对恢复过程中的工具与重试成本。

## 组合服务调度反例

[Ray 子仓 808ec2f](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50735544419) 在四张新合成表上复测调度。沿用同一模型与留出指令，改变数据、到达顺序、超时分布和服务组合。每个窗口有四项服务，其中一项受保护。每项都要完成两组共八次调用才算成功。任一窗口的受保护服务数或完成总数下降，拒绝候选。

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

[Ray 子仓 c61435c](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50739240521) 保留原受保护优先策略的失败样例，另测新候选。调度器只依据已收到的执行结果、待处理任务和剩余派发次数判断配对服务是否仍可完成。优先保障仍有机会完成的受保护服务，再处理其他可完成的服务。没有可完成的配对时，单项调用仍单独计分。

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

[Ray 子仓 8c3a62a](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50744082383) 在同一个串行工具 Actor 上比较两种派发顺序。每个窗口给每个租户四组额度，每组四次调用，重试最多一组且计入额度。执行端检查任务归属、输入摘要、尝试序号和余额。四个窗口轮换先手租户，组内都使用依赖调度。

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

[Ray 子仓 86d0a6c](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50747257258) 将双租户配额试验中的每一组工具调用放入独立子进程。Harness 在启动前扣减额度，限制子进程的 CPU 时间、普通文件写入和输入大小。工具执行后，父进程等待子进程退出，清理临时目录，核验回执，再决定是否允许重试。

[进程租约候选](examples/sandbox-candidate.json)覆盖 64 组执行，其中 38 组正常退出，26 组在写出结果后的等待阶段被中断。超时组保留成本且不给成功分。两种策略合计 256 次工具调用，已含 14 组重试，结束时活跃租约为零。带归档复核时，总控按顺序核对每一组的租户、尝试、扣费、退出状态和回收记录。默认组合保持不变。

```sh
python3 -B control.py --sandbox
python3 -B control.py --sandbox --archive /path/to/sandbox-cpu-report.zip
```

当前后端在同一个 CPU 工作容器内执行固定的合成工具。测试验证了进程生命周期，尚未覆盖不受信任程序的安全隔离、每租户独立容器或虚机。下一步验证父执行者异常退出后，由独立监管组件核对未归还租约与已消耗额度。

## 运行中采集沙箱指标

[Ray 子仓 a32f35c](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50756951008) 在 CPU 工作容器内用 Prometheus Python 客户端临时开放回环地址的 `/metrics`。在启动时、每个窗口首笔租约执行期间、每个窗口回收后分别读取一次。探针时间计入租约耗时，不据此比较跨轮性能。运行结束关闭监听端口。

[遥测候选](examples/telemetry-candidate.json)仅保存汇总。带归档时，总控从已核对的租约独立重建 17 次采集的预期值。在途任务已扣费，尚不能记作已回收。末次四项计数依次为 256 次计费调用、其中 56 次重试调用、64 组回收、其中 26 组中断。缺帧、时间倒退、跨租户错记或在途计数不符均拒绝。默认组合不变。

```sh
python3 -B control.py --telemetry
python3 -B control.py --telemetry --archive /path/to/telemetry-cpu-report.zip
```

当前只验证采集端和同一容器内的 HTTP 拉取，尚未部署 Prometheus 时序库、Grafana 或 NPU 监控。下一步由独立采集进程观察执行者退出，区分采集失联、租约未归还和业务失败，缺观测时禁止自动扩容。
