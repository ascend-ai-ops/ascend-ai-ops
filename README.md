<div align="center">

<img src="docs/mark.svg" width="80" alt="">

# Ascend AI Ops

**让在线推理和模型训练用好同一批算力。**

面向异构集群的运维与训推优化框架，优先适配昇腾。

[系统架构](docs/global-ops.md)　·　[全部仓库](#全部仓库)　·　[验证记录](VALIDATION.md)　·　[项目路线](docs/AI-Ops.md)

</div>

---

## 一批算力，两种负载

白天，在线问答要及时响应。夜里，训练任务要按时交付。如果两者同时进入高峰，怎样分配资源？

我们先把客户的租户隔离、响应时限和最低训练进度写成约束，再比较调度、推理引擎和算子方案。每次改动都要说明同样的预算能完成多少合格任务，以及效果变差时怎样安全退回。

| 从这里开始 | 可以查看 |
| --- | --- |
| [集群运管](observability/README.md) | Ray 如何核对资源租约，监控断开时如何暂停新任务 |
| [引擎与算子](docs/upstreams.md) | SGLang、vLLM 和昇腾算子的改动会影响哪些工作负载 |
| [策略演进](docs/rsi-loop.pdf) | 如何分别评估局部优化、全局收益和提出方案的方法 |
| [运营商场景](docs/operator-scope.md) | 从企业模型接口到算力租赁，客户授权如何限定调度范围 |

## 一个已验证的例子

在单机双容器的 CPU 实验中，头节点跨容器读取了 13 次指标。11 次与工作节点记录一致，2 次因主动关闭端口而被拒绝。采集恢复后，连续两次核对通过才允许开启下一个任务窗口。

[查看实验摘要](examples/peer-candidate.json) · [查看总控回归](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/workflows/contract.yml)

当前验证使用合成任务。昇腾实机性能与客户现场运行效果仍待验证。

<!-- repository-map -->
## 全部仓库

本仓管理 **6 个团队仓** 和 **34 个公共上游**。仓名直达项目，短提交号指向复测基点。所有团队仓均已公开，可在 [GitHub 组织](https://github.com/ascend-ai-ops) 中浏览。

### 团队仓

| 仓库 | 职责与验证范围 | 基点 |
|---|---|---|
| [ray-ascend](https://github.com/ascend-ai-ops/ray-ascend) | 调度与设备适配 · CPU 双容器已验证 | [17a9666](https://github.com/ascend-ai-ops/ray-ascend/tree/17a96663801503e9ecc458a6c31462a819ef40d4) |
| [inference-rsi](https://github.com/ascend-ai-ops/inference-rsi) | 跨引擎实验 · 暂停 | 历史索引 |
| [RSI-Harness](https://github.com/ascend-ai-ops/RSI-Harness) | 固定模型下的 Harness 训练与评测 · 脚本实验 | [c62a2ee](https://github.com/ascend-ai-ops/RSI-Harness/tree/c62a2eeb615eef61f4b55f13426370a3aa384afe) |
| [RSI-Infra](https://github.com/ascend-ai-ops/RSI-Infra) | 沙箱制品 · Docker 配对验证 | [ab4a9e7](https://github.com/ascend-ai-ops/RSI-Infra/tree/ab4a9e704b10941ab58b7289c2bb5202ae07ff6a) |
| [vllm-ascend](https://github.com/ascend-ai-ops/vllm-ascend) | 昇腾引擎 · 团队 fork，已核源码 | [6fd6ea1](https://github.com/ascend-ai-ops/vllm-ascend/tree/6fd6ea161b904ee4b379f6a18bc29d3e076cf25a) |
| [vllm-ascend-dispatch-ab](https://github.com/ascend-ai-ops/vllm-ascend-dispatch-ab) | 图下发实验 · 旧样例版本不匹配 | [bc2f051](https://github.com/ascend-ai-ops/vllm-ascend-dispatch-ab/tree/bc2f051b79034da94a8a7554731bc61d982ecd8b) |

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

<details>
<summary>展开七层架构图</summary>

![全域管理与联合提效](docs/overview.png)

</details>
