# 公共上游与两条复测路线

**2026 年 12 月 21 日**，总控登记 34 个公共上游。每个仓都保留 GitHub 仓库 ID、分支、完整提交、角色与变更影响范围。[上游清单](../upstreams.lock.json)记录观察起点，[团队清单](repositories.md)记录团队维护、复测或参考的对象。上游默认分支提交只用于比较。实际构建需另选彼此兼容的版本，保留上一套已验收组合。

~~~mermaid
flowchart TB
  P["客户原则、目标、权限与预算"] --> C["总控仓 · 版本、证据、审批与回退"]
  subgraph A["运行管理"]
    S["节点、容器、虚机、加速卡"] --> R["Kubernetes · Ray · KubeRay"]
    S --> E["主机与设备指标 · OpenTelemetry"]
    R --> E
    E --> M["Prometheus · Loki"]
    M --> G["Grafana · Alertmanager"]
  end
  subgraph B["训推优化"]
    W["模型、任务、请求分布、卡型与网络"] --> I["vLLM · SGLang · 训练框架"]
    I --> K["图编译、通信、KV 缓存及算子"]
    K --> Q["同负载数值、性能与资源对照"]
  end
  G --> C
  Q --> C
  C -->|提出受限运行方案| R
  C -->|分配验证预算| W
  I -->|延迟、吞吐、训练进度| E
  H["团队 RSI-Harness · 固定模型下训练与评测 Harness"] -->|任务与工具证据| C
~~~

图示为目标协作关系。当前总控能检查来源、计算复测范围、复核部分脱敏证据，不能直接写入生产环境。

## 一　让运行管理能持续回答资源在哪里、归谁、用得怎样

| 范围 | 公共仓 | 升级要回答的问题 |
|---|---|---|
| 采集、查询和响应 | Prometheus、node_exporter、cAdvisor、Alertmanager、Grafana、Loki、OpenTelemetry Collector Contrib | 主机、容器、模型服务与任务能否关联？断连、缺指标和计数重置时能否停止误调度？ |
| 异构设备 | MindCluster、DCGM Exporter、ROCm Device Metrics Exporter | 逻辑配额对应哪块设备？指标过期和设备不可分配能否单独表达？ |
| 调度、部署与隔离 | Kubernetes、containerd、KubeVirt、Firecracker、Ray、KubeRay、Ray-Ascend | 能否识别主机与网络故障域？任务退出后，资源是否真实释放？ |

本轮落地了[Prometheus 记录及告警规则](../observability/prometheus.rules.yml)和 [Grafana 六面板模板](../observability/grafana.json)。两条规则和六条面板查询已通过[隔离服务联调](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/51026829410)。[双容器试验](https://github.com/ascend-ai-ops/ray-ascend/actions/runs/50817213597)已验证头节点按窗口抓取工作容器的指标，采集断开时暂停开启新窗口。[接入说明](../observability/README.md)列出可验证的指标与限制。下一步在授权的隔离测试网中验证常驻抓取、长期断连和进程重启，不以无数据推断零占用。

## 二　根据资源、芯片、模型和任务选择要改的代码

| 范围 | 公共仓 | 变更与准入 |
|---|---|---|
| 引擎、缓存和传输 | vLLM、vLLM-Ascend、SGLang、Mooncake、llama.cpp | 批量、抢占、KV 布局、跨机传输和图回放。固定模型、权重、请求与预算，比较首字时延、逐字时延和训练干扰 |
| 运行时、编译与算子 | PyTorch、Ascend/pytorch、Triton、Triton-Ascend、SGL Kernel NPU、CUTLASS、FlashAttention、AITER、oneDNN | 先核对卡型、数据类型、形状和回退分支，再改调度代码、算子实现、分块与编译。逐设备做参考输出、误差、内存和吞吐对照 |
| 训练、采样与评估 | MindSpeed-RL、verl、Agent Lightning | [单订单末步](operator-entry.md#第-4-步的-cpu-轨迹交接)已使用 Agent Lightning 1.0.4（`3c7741d`，MIT）的进程内轨迹管理。Ray-Ascend 执行梯度更新。完整外部训练选型、MindSpeed-RL 和独立留出仍待验证。 |

每次提出代码修改时记录上游基点、团队补丁、构建依赖、模型及分词器、设备型号、网卡与链路实测、输入输出长度、并发分布、租户保底和回退版本。先对单项补丁做正确性回归，再检查引擎、算子、拓扑、容器和在线服务与训练的组合。策略不能越过授权，单项提速不能抵消服务质量或训练进度下降。当前 CLI 只筛选设备族和任务类别，实际测量需另在目标机完成。

### 本轮实际发现

- [vLLM 真实变化](https://github.com/vllm-project/vllm/compare/8cd19a63a633757e18c60091d4e7573e7bfcfb31...a1fb5e0685e9d88fc56af81305e62a17bc3ea7e7)为两个提交、八个文件。[复测案例](../examples/vllm-review.json)将三个共享或待判明文件、两个 NVIDIA 实现、一个 AMD 实现和两个测试文件分开。共享接口变化要复核昇腾适配。NVIDIA MoE 文件触发专家路由检查，不能推导其他卡型受益。分类基于所给文件清单，未知路径按共享处理，人工复核后才能缩小范围。
- [团队 vLLM-Ascend 源码核对](../examples/engine-pair.json)确认 910B 默认构建引用 vLLM v0.27.1、CANN 9.1.0、torch 2.10.0、torch-npu 2.10.0.post4 与 triton-ascend 3.2.2。图下发实验的五份来源文件仅一份相同，三份变化、一份缺失。旧证据被阻断，需以匹配的基点重建。融合 RMSNorm 主机分块与设备内核的 14 个声明键匹配，尚未验证运行时、精度或性能。
- [SGLang 调度](https://github.com/sgl-project/sglang/blob/21a0050bd8227b5a9421c052069563f2742c7bf1/python/sglang/srt/managers/scheduler.py)与 [vLLM 调度](https://github.com/vllm-project/vllm/blob/8cd19a63a633757e18c60091d4e7573e7bfcfb31/vllm/v1/core/sched/scheduler.py)已记录各自的源码对象。两个引擎分别定义了 [SGLang 首字耗时](https://github.com/sgl-project/sglang/blob/21a0050bd8227b5a9421c052069563f2742c7bf1/python/sglang/srt/observability/metrics_collector.py)和 [vLLM 首字耗时](https://github.com/vllm-project/vllm/blob/8cd19a63a633757e18c60091d4e7573e7bfcfb31/vllm/v1/metrics/loggers.py)。接入时需检验桶边界、排队时间、标签、缓存命中与请求群体的差别。

## 如何使用

~~~sh
python3 -B control.py --inventory
python3 -B control.py --upstream prometheus/prometheus
python3 -B control.py --upstream sgl-project/sgl-kernel-npu --chip ascend --task prefill
python3 -B control.py --comparison examples/vllm-review.json --chip cuda --task moe
python3 -B control.py --upstream ROCm/aiter --chip rocm --task decode
python3 -B control.py --upstream Ascend/MindSpeed-RL --chip ascend --task rl
python3 -B control.py --upstream ggml-org/llama.cpp --chip cpu --task decode
python3 -B -I engine_pair.py --fork "$FORK" --dispatch "$DISPATCH"
~~~

最后一条要求两个已授权的本地团队仓，只读取固定 Git 对象。其他命令离线读取总控清单。上游图的 review 边表示需要检查的下游，不能当成强制安装依赖。public_plan 表达上游改动，team_engine_evidence 标注团队历史版本。私有推理仓的暂停仍阻断相关评测和业务回放。

以下命令另需网络。每仓只读取一次公开 GitHub 引用，核对 ID、组织、仓名与分支。不使用私有凭据，不拉源码，不改上游，不自动升级。退出码 1 表示有变化待核，2 表示存在未确认条目，网络或身份异常不能当作版本一致。

~~~sh
python3 -B watch.py --upstream prometheus/prometheus --upstream grafana/grafana
python3 -B watch.py --track operations
python3 -B watch.py --track optimization
~~~

## 公共仓版本索引

### 运行管理

| 公共仓 | 观察分支 | 固定提交 |
|---|---|---|
| prometheus/node_exporter | master | [c6e43ff02](https://github.com/prometheus/node_exporter/tree/c6e43ff0230c20abfd84f2b5d92adb8eea4b5c88) |
| prometheus/prometheus | main | [032e10b20](https://github.com/prometheus/prometheus/tree/032e10b20723050d460ef9c273c4321e5af207b5) |
| prometheus/alertmanager | main | [448acfea2](https://github.com/prometheus/alertmanager/tree/448acfea2e7a9ac15e4b2d678a7e5e6e552e1700) |
| grafana/grafana | main | [245bff35c](https://github.com/grafana/grafana/tree/245bff35ca89776c537c1ed55b659210c4298789) |
| grafana/loki | main | [a501bb002](https://github.com/grafana/loki/tree/a501bb0029462be29f8cb2499d9a605d6d905c27) |
| open-telemetry/opentelemetry-collector-contrib | main | [6b473f899](https://github.com/open-telemetry/opentelemetry-collector-contrib/tree/6b473f899e22ca23af797dbf85b7802a5061aca8) |
| google/cadvisor | master | [5310e963b](https://github.com/google/cadvisor/tree/5310e963bc92b01c7cebc9badfa3e9bbf12486a4) |
| NVIDIA/dcgm-exporter | main | [517dd340b](https://github.com/NVIDIA/dcgm-exporter/tree/517dd340bea6a7af9688a0f39992b203aec21bfe) |
| ROCm/device-metrics-exporter | main | [591280724](https://github.com/ROCm/device-metrics-exporter/tree/591280724fdd48d21ff377fdf7b61c62329808e5) |
| Ascend/mind-cluster | master | [9149a5b8f](https://github.com/Ascend/mind-cluster/tree/9149a5b8f7c22bd92f3f4f41ee4644e70392931c) |
| kubernetes/kubernetes | master | [b189a4bf6](https://github.com/kubernetes/kubernetes/tree/b189a4bf65ab63bca315dd11d7594963eaedb7b2) |
| containerd/containerd | main | [8f7d548cb](https://github.com/containerd/containerd/tree/8f7d548cb917374025d081a24fb5043faea5965f) |
| kubevirt/kubevirt | main | [2ec3ea78d](https://github.com/kubevirt/kubevirt/tree/2ec3ea78d3ae326d828a3797bf78f2f8d71d1810) |
| firecracker-microvm/firecracker | main | [102366d22](https://github.com/firecracker-microvm/firecracker/tree/102366d22f68a2005a5b48159d8199935070743f) |
| ray-project/ray | master | [0095c4131](https://github.com/ray-project/ray/tree/0095c4131583854d353c289839833f6f6a70002d) |
| kuberay-project/kuberay | master | [ea730ab1d](https://github.com/kuberay-project/kuberay/tree/ea730ab1db71d2e918b84d099d671a0fdcd4535f) |
| Ascend/ray-ascend | master | [4f43da56d](https://github.com/Ascend/ray-ascend/tree/4f43da56d2a55058f9d61a6950398392a32b1ea0) |

### 训推与算子优化

| 公共仓 | 观察分支 | 固定提交 |
|---|---|---|
| pytorch/pytorch | main | [f6136bb8c](https://github.com/pytorch/pytorch/tree/f6136bb8c59742ab0ce04be542c012ae8474ed05) |
| Ascend/pytorch | master | [46d23b9f0](https://github.com/Ascend/pytorch/tree/46d23b9f0ca157c82623609491459764c419d60e) |
| vllm-project/vllm | main | [8cd19a63a](https://github.com/vllm-project/vllm/tree/8cd19a63a633757e18c60091d4e7573e7bfcfb31) |
| vllm-project/vllm-ascend | main | [606621522](https://github.com/vllm-project/vllm-ascend/tree/606621522efcc1bc0949de93a1ceb91b4e1083b8) |
| sgl-project/sglang | main | [21a0050bd](https://github.com/sgl-project/sglang/tree/21a0050bd8227b5a9421c052069563f2742c7bf1) |
| sgl-project/sgl-kernel-npu | main | [b443155a8](https://github.com/sgl-project/sgl-kernel-npu/tree/b443155a827c1a86847deeece99fce15087120e5) |
| triton-lang/triton | main | [56961f919](https://github.com/triton-lang/triton/tree/56961f9194aca0dfd09f9d4282dd218e7972e425) |
| Ascend/triton-ascend | main | [865691e2e](https://github.com/Ascend/triton-ascend/tree/865691e2e9b656bc58008170207b4108d92e8dd1) |
| NVIDIA/cutlass | main | [e85fea63e](https://github.com/NVIDIA/cutlass/tree/e85fea63e8f7c25dbfef3077ba440dab3a033f3a) |
| ROCm/aiter | main | [f8749e663](https://github.com/ROCm/aiter/tree/f8749e663011c5e61e44c329f49afa9e307b7cab) |
| Dao-AILab/flash-attention | main | [0d0376354](https://github.com/Dao-AILab/flash-attention/tree/0d0376354223f4be5ce48fb373f44753164431f9) |
| kvcache-ai/Mooncake | main | [30c4fd063](https://github.com/kvcache-ai/Mooncake/tree/30c4fd0638ccba0fdfd90e03dc5f9afd6096082a) |
| Ascend/MindSpeed-RL | master | [26c21e64f](https://github.com/Ascend/MindSpeed-RL/tree/26c21e64f84ae8cd26de9483292349a1850099cf) |
| verl-project/verl | main | [531dd74aa](https://github.com/verl-project/verl/tree/531dd74aab2184ad83f131c92c9387a45785bc05) |
| microsoft/agent-lightning | main | [3c7741de4](https://github.com/microsoft/agent-lightning/tree/3c7741de4d2e5cc67878c28ac2b1f9729bd2b739) |
| ggml-org/llama.cpp | master | [38551e82b](https://github.com/ggml-org/llama.cpp/tree/38551e82b479a0275da98c5593b78124f5cd8593) |
| uxlfoundation/oneDNN | main | [5843300f0](https://github.com/uxlfoundation/oneDNN/tree/5843300f00c05052c61a60fbb8801423bb951986) |
