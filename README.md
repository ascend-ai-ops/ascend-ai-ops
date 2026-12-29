<div align="center">

<img src="docs/mark.svg" width="80" alt="">

# Ascend AI Ops

**统一运营网络、存储、文件系统、异构算力与 AI 业务，持续提升每笔订单的交付质量与资源效率。**

优先适配昇腾。覆盖[资源调度、训练、推理、Agent 与成本治理](docs/business-ops.md)。权限、租户隔离和审计贯穿各层。

[跨域架构与六层 RSI](docs/domain-evolution.md)　·　[系统架构](docs/global-ops.md)　·　[全部仓库](#全部仓库)　·　[验证记录](VALIDATION.md)　·　[项目路线](docs/AI-Ops.md)

</div>

**[一笔订单的三类交付与复算](docs/operator-entry.md)**　[GitHub CPU 合成订单 52459599721-1](examples/order-52459599721/verified.json) 通过独立审核。8/8 条保护告警、964/964 条普通命令按时。第 4 步使用 Agent Lightning 管理的 384 条轨迹，Ray-Ascend 完成更新。收件端加载原件，Linux 客体完成表格任务并回收。

保留原服务，平台与计量负责人只读核查原单就绪至复制开始的等待。[离线模型提案](docs/operator-entry.md#给值班长的离线复核意见)待人审。客户关单挂起，未授权生产变更或发布。[历史快照](observability/README.md#单订单交付历史快照) · [现场接入条件](docs/operator-scope.md) · [验收索引](VALIDATION.md#单订单验收索引)

**[推理性能前沿与运营商容量决策](docs/inference-frontier.md)**　·　[八页 PDF](docs/inference-frontier.pdf)　·　[离线容量计算器](https://github.com/ascend-ai-ops/ascend-ai-ops/raw/refs/heads/codex/platform/docs/inference-frontier.html)

## 七层架构

沿业务路径核对网络、数据和计算依赖。各域按本地权限运行，统一审核服务质量、恢复能力与成本。[双层 RSI 留出实验](docs/held-method.md)比较了两种提案方法，保留原策略。网元与存储设备尚未接入客户现场。

[![七层目标架构与两级 RSI 反馈回路](https://raw.githubusercontent.com/ascend-ai-ops/ascend-ai-ops/codex/platform/docs/overview.png)](https://raw.githubusercontent.com/ascend-ai-ops/ascend-ai-ops/codex/platform/docs/overview.png)

[人工接管时如何保障业务](docs/inflight.md)　·　[高峰期要不要预留算力](docs/capacity.md)　·　[训练任务如何换机](docs/relay.md)　·　[哪些操作由客户决定](docs/operator-scope.md)

## 视频讲解

| [![全域算力管理](https://raw.githubusercontent.com/ascend-ai-ops/ascend-ai-ops/codex/films/01-Global-Ops.jpg)](https://ascend-ai-ops.github.io/ascend-ai-ops/#architecture) | [![天翼云的一天](https://raw.githubusercontent.com/ascend-ai-ops/ascend-ai-ops/codex/films/02-CTYun-Day.jpg)](https://ascend-ai-ops.github.io/ascend-ai-ops/#operator) |
| :--- | :--- |
| [▶ 架构与运行机制](https://ascend-ai-ops.github.io/ascend-ai-ops/#architecture) · 03:25 | [▶ 天翼云的一天](https://ascend-ai-ops.github.io/ascend-ai-ops/#operator) · 02:33 |
| 推理与训练争用算力时，如何分配资源、评估收益和切换人工审批？ | 内部装维、企业模型服务和算力租赁，如何分别调度与隔离？ |

两支视频展示目标设计。天翼云场景基于公开资料推演，尚未在客户现场验证。[查看验证进度](https://github.com/ascend-ai-ops/ascend-ai-ops/blob/codex/platform/VALIDATION.md)

## 晚高峰联合演练

[单订单工作流](.github/workflows/operator-entry.yml)串联监控中断、备用观测、助手回退、接替训练、计量与独立收件。[早期 Grafana 阻塞演练](docs/outage.md)和[跨机恢复实验](docs/migration.md)各自保留原始条件与结论。

[跨仓实验](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/workflows/outage.yml) · [早期双容器观测](examples/peer-candidate.json) · [总控回归](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/workflows/contract.yml)

合成订单只验证了进程内轨迹管理。完整外部训练后端、昇腾实机性能和客户现场仍待验证。

<!-- repository-map -->
## 全部仓库

本仓管理 **7 个团队仓** 和 **34 个公共上游**。仓名直达项目，短提交号指向复测基点。所有团队仓均已公开，可在 [GitHub 组织](https://github.com/ascend-ai-ops) 中浏览。

### 团队仓

| 仓库 | 职责与验证范围 | 基点 |
|---|---|---|
| [ascend-serving](https://github.com/ascend-ai-ops/ascend-serving) | 已有端点接入与 Kubernetes 发布回滚 · CPU 验证 | [fa951f8](https://github.com/ascend-ai-ops/ascend-serving/tree/fa951f87b014aa2045694051c9488ce3c5fba8e6) |
| [ray-ascend](https://github.com/ascend-ai-ops/ray-ascend) | 调度与设备适配 · CPU 双容器已验证 | [17a9666](https://github.com/ascend-ai-ops/ray-ascend/tree/17a96663801503e9ecc458a6c31462a819ef40d4) |
| [inference-rsi](https://github.com/ascend-ai-ops/inference-rsi) | 跨引擎实验 · 暂停 | 历史索引 |
| [RSI-Harness](https://github.com/ascend-ai-ops/RSI-Harness) | 固定模型下的 Harness 训练与评测 · 脚本实验 | [c62a2ee](https://github.com/ascend-ai-ops/RSI-Harness/tree/c62a2eeb615eef61f4b55f13426370a3aa384afe) |
| [RSI-Infra](https://github.com/ascend-ai-ops/RSI-Infra) | 沙箱制品 · Docker 配对验证 | [ab4a9e7](https://github.com/ascend-ai-ops/RSI-Infra/tree/ab4a9e704b10941ab58b7289c2bb5202ae07ff6a) |
| [vllm-ascend](https://github.com/ascend-ai-ops/vllm-ascend) | 昇腾引擎 · 团队 fork，已核源码 | [6fd6ea1](https://github.com/ascend-ai-ops/vllm-ascend/tree/6fd6ea161b904ee4b379f6a18bc29d3e076cf25a) |
| [vllm-ascend-dispatch-ab](https://github.com/ascend-ai-ops/vllm-ascend-dispatch-ab) | 图下发实验 · 旧样例版本不匹配 | [bc2f051](https://github.com/ascend-ai-ops/vllm-ascend-dispatch-ab/tree/bc2f051b79034da94a8a7554731bc61d982ecd8b) |

**跨仓专项验证**　[工单接收与 Pod 替换](docs/recipient.md) · [54fdb0d](https://github.com/ascend-ai-ops/ascend-serving/tree/54fdb0dee364e1e5cf14d463beefce0e182f9409) · [CI](https://github.com/ascend-ai-ops/ascend-serving/actions/runs/51400868680)　｜　[双节点调用计时](docs/irregular.md) · [de511ca](https://github.com/ascend-ai-ops/ray-ascend/tree/de511ca906b36322e703402f69d5d68170c8ac8a) · [CI](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/51392255920)

### 监控开发仓

两份组织 fork 对应下方的官方上游。服务验证使用发布镜像，源码改造另行验收。

- [ascend-ai-ops/grafana](https://github.com/ascend-ai-ops/grafana) · [官方基线 245bff3](https://github.com/grafana/grafana/tree/245bff35ca89776c537c1ed55b659210c4298789)
- [ascend-ai-ops/prometheus](https://github.com/ascend-ai-ops/prometheus) · [官方基线 032e10b](https://github.com/prometheus/prometheus/tree/032e10b20723050d460ef9c273c4321e5af207b5)

[监控联调](observability/README.md) · [资源调度与训推实验](docs/engine-lab.md)

<details>
<summary>运行管理 · 展开公共仓库</summary>

### 运行管理

| 领域 | 公共上游 |
|---|---|
| 指标、日志与告警 | [prometheus/node_exporter](https://github.com/prometheus/node_exporter) · [prometheus/prometheus](https://github.com/prometheus/prometheus) · [prometheus/alertmanager](https://github.com/prometheus/alertmanager) · [grafana/grafana](https://github.com/grafana/grafana) · [grafana/loki](https://github.com/grafana/loki) · [open-telemetry/opentelemetry-collector-contrib](https://github.com/open-telemetry/opentelemetry-collector-contrib) · [google/cadvisor](https://github.com/google/cadvisor) |
| 异构设备监控 | [NVIDIA/dcgm-exporter](https://github.com/NVIDIA/dcgm-exporter) · [ROCm/device-metrics-exporter](https://github.com/ROCm/device-metrics-exporter) · [Ascend/mind-cluster](https://github.com/Ascend/mind-cluster) |
| 编排与隔离 | [kubernetes/kubernetes](https://github.com/kubernetes/kubernetes) · [containerd/containerd](https://github.com/containerd/containerd) · [kubevirt/kubevirt](https://github.com/kubevirt/kubevirt) · [firecracker-microvm/firecracker](https://github.com/firecracker-microvm/firecracker) |
| 分布式调度 | [ray-project/ray](https://github.com/ray-project/ray) · [kuberay-project/kuberay](https://github.com/kuberay-project/kuberay) · [Ascend/ray-ascend](https://github.com/Ascend/ray-ascend) |

</details>

<details>
<summary>训推与算子优化 · 展开公共仓库</summary>

### 训推与算子优化

| 领域 | 公共上游 |
|---|---|
| 推理与缓存 | [vllm-project/vllm](https://github.com/vllm-project/vllm) · [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) · [sgl-project/sglang](https://github.com/sgl-project/sglang) · [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake) · [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) |
| 训练与智能体 | [Ascend/MindSpeed-RL](https://github.com/Ascend/MindSpeed-RL) · [verl-project/verl](https://github.com/verl-project/verl) · [microsoft/agent-lightning](https://github.com/microsoft/agent-lightning) |
| 张量框架与编译 | [pytorch/pytorch](https://github.com/pytorch/pytorch) · [Ascend/pytorch](https://github.com/Ascend/pytorch) · [triton-lang/triton](https://github.com/triton-lang/triton) · [Ascend/triton-ascend](https://github.com/Ascend/triton-ascend) |
| 算子与内核 | [sgl-project/sgl-kernel-npu](https://github.com/sgl-project/sgl-kernel-npu) · [NVIDIA/cutlass](https://github.com/NVIDIA/cutlass) · [ROCm/aiter](https://github.com/ROCm/aiter) · [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) · [uxlfoundation/oneDNN](https://github.com/uxlfoundation/oneDNN) |

</details>

公共仓按提交跟踪，部署兼容性需另行验收。[公共仓版本与复测路线](docs/upstreams.md) · [团队版本与证据](docs/repositories.md) · [全部工作流](https://github.com/ascend-ai-ops/ascend-ai-ops/actions)

<!-- /repository-map -->
