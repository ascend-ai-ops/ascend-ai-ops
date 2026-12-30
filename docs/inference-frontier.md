# 推理性能前沿与运营商容量决策

2026 年 12 月 27 日 · Ascend AI Ops · 技术评审版

**12 月 29 日补充**　[新单 52459599721-1](operator-entry.md#订单-52459599721-的三类交付) 在 `5e70cd3` 完成 CPU 末步轨迹交接和隔离加载，964/964 条普通命令按时。不同运行不能直接比较提速。下列 PDF、离线 HTML 和第 8 节数据保留 12 月 27 日版本。

**装机与派流**　运行 `python3 -B operator_entry.py engine-capacity` 复算[固定配置与条件下界](engine-lab.md#无卸载装机筛选)。假设 8 × 64 GiB、单副本无卸载，常驻文本 FFN 加一份 8K KV，DeepSeek-R1-0528 W8A8 至少需约 613.022 GiB，超过总量。MiniCPM-o 4.5 BF16 的 11.25 GiB 下界仍缺逐卡分片及工作区证据。CPU 工具策略每批 4 条命令，无法据此给大模型指定并发度。按有效 100 Gbit/s，两模型的整份 KV 串行传输均超出原单追加余量。[两引擎的版本与参照](engine-lab.md#四格证据与比较对象)均缺同条件实测，保留原服务，不承诺吞吐。

[下载八页 PDF](https://github.com/ascend-ai-ops/ascend-ai-ops/raw/refs/heads/codex/platform/docs/inference-frontier.pdf)　·　[下载含容量计算器的离线 HTML](https://github.com/ascend-ai-ops/ascend-ai-ops/raw/refs/heads/codex/platform/docs/inference-frontier.html)　·　[查看数据与原始日志](inference-frontier.csv)

离线版在浏览器中打开，点顶部「容量计算器」可替换输入输出长度、峰值流量、合格率、租用价格和备用规模。参数留在当前页面，算例不会改写第七页的原始假设。

## 01　同样的设备，承诺更快响应要付出多少容量

**建议先确定每类业务的响应时间与质量底线，再按满足这些条件的请求量配置资源。** 对装维助手，关注用户要等多久。对开放模型 API，关注同时服务多少请求。对算力租户，关注保留容量、可恢复进度和账单。三者共用基础设施，验收指标各自独立。

**57.5%**　DeepSeek-R1 在 NVIDIA 提交的同一款 72 卡 GB300 系统上，从 Server 到 Interactive，系统吞吐从 596,944 降至 253,506 token/s。P99 每输出一个 token 的时间从 76.85 降至 14.72 ms。若按 Server 数字卖交互容量，估算值会达到交互实绩的 2.35 倍。两次提交允许不同配置，差值包含优化策略和负载条件的影响。[Server 日志](https://github.com/mlcommons/inference_results_v6.1/blob/6623c6c8bac460c46a8768ac261bc0889c9c7f13/closed/NVIDIA/results/GB300-NVL72_GB300-288GB_aarch64x72_TRT/deepseek-r1/Server/performance/run_1/mlperf_log_summary.txt) · [Interactive 日志](https://github.com/mlcommons/inference_results_v6.1/blob/6623c6c8bac460c46a8768ac261bc0889c9c7f13/closed/NVIDIA/results/GB300-NVL72_GB300-288GB_aarch64x72_TRT/deepseek-r1/Interactive/performance/run_1/mlperf_log_summary.txt)

**37.2%**　vLLM Ascend 披露，64 卡昇腾 910C 上，DeepSeek-R1 W8A8 处理 128k 输入时，改变预填充并行布局后首字等待从 73.2 降为 46.0 秒，但逐 token 时间从 82 增至 83 ms。长文分析可受益，在线客服仍需控制输入长度。[原始条件](https://docs.vllm.ai/projects/ascend/en/v0.13.0/user_guide/feature_guide/context_parallel.html)

**246.95 ms**　12 月 27 日串行订单 `52092437509-1` 遇到 Grafana 停顿和人工接管，最慢保护告警距 250 ms 门槛只剩 3.05 ms。普通命令按演练门槛有 24 条迟到。暂缓发布。昇腾吞吐与客户降本幅度尚待实测。[运行记录](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52092437509)

### 建议本次评审拍板的三件事

1. 给内部助手、对外 API、批处理和租赁算力分别定服务目标。授权范围、隔离、可追溯结算是硬约束。
2. 优先接入一条客户授权的匿名请求轨迹，贯通请求、引擎、设备、链路和订单号。先解释每一笔的排队、首字和生成耗时。
3. 确认第一笔昇腾实机验证的可用资源、责任人和可回退基线。资源波动期只动调度。低风险的稳定窗口才允许隔离实验。

## 02　公开基准能回答哪些规模问题

[MLPerf Inference v6.1](https://mlcommons.org/2026/09/mlperf-inference-v6.1-results/) 于 2026 年 9 月发布。以下是对[固定版提交表](https://github.com/mlcommons/inference_results_v6.1/blob/6623c6c8bac460c46a8768ac261bc0889c9c7f13/summary.csv)的二次计算。只在同模型、同场景下找极值。各行对应的任务、精度和输入输出分布不同。

### Server 场景下的吞吐规模

| 模型 | 样本行 | 最大系统吞吐 token/s | 对应配置 | 最高每卡均摊 token/s | 对应配置 |
|---|---:|---:|---|---:|---|
| DeepSeek-R1 | 30 | 2,405,310 | 512 × MI355X | 8,846.5 | 8 × B300 |
| gpt-oss-120b | 53 | 5,392,930 | 512 × MI355X | 16,117.9 | 72 × GB300 |
| Llama 2 70B 99.9 | 39 | 944,902 | 72 × GB300 | 15,998.0 | 8 × GB300 |
| Llama 3.1 8B | 21 | 173,950 | 8 × B300 | 21,743.8 | 8 × B300 |

每卡均摊为系统吞吐除以加速器数，不能当作单卡可独立装载该模型或单用户生成速度。R1 的 512 卡系统均摊约 4,698 token/s，另一个 8 卡系统合计 70,771.7 token/s。硬件、软件、通信域和并发策略一起变化，无法据此估算同类设备从 8 卡扩到 512 卡的效率。

### 同为 512 卡，推理引擎也随模型变化

Crusoe 的 R1 提交使用 SGLang 0.5.15.post1，权重标记 fp4。gpt-oss-120b 提交使用 vLLM 0.22.1，权重标记 mxfp4。两者 Offline 各为 2,901,950 和 5,749,440 token/s。离线吞吐适合批量任务预算，在线报价要加上时延约束。[提交表与环境](https://github.com/mlcommons/inference_results_v6.1/tree/6623c6c8bac460c46a8768ac261bc0889c9c7f13/closed/Crusoe) · [AMD 复现说明](https://rocm.blogs.amd.com/artificial-intelligence/mlperf-inf_v6.1-repro/README.html)

R1 Interactive 的 available 条目中，Azure 72 × GB300 为 260,098 token/s。NVIDIA 72 × Vera Rubin 的 preview 条目约 652,750 token/s。这里保留预览值供路线研判，采购基线仅使用已供货组。[筛选数据](inference-frontier.csv)

### 筛选边界

Closed、datacenter、available、errors 为 0、有加速器、单位 Tokens/s。Server 与 Offline 另限 inferred 为 0。Interactive 在该版汇总中均标为 1，单列保留。第 3 页的四项对照逐份核对 VALID 性能日志。上述极值仅覆盖该快照及筛选条件，未计入能耗、报价和未提交系统。

## 03　首字、逐字和整次请求要分开看

固定 NVIDIA、GB300 NVL72、72 卡、FP4 权重和同一模型，读取两种服务场景的原始日志。TTFT 是等待首个 token 的时间，TPOT 是后续每个输出 token 的平均耗时。下表 P99 按各自分布独立统计，不能把两个 P99 相加推导整次请求 P99。

| 模型与原始日志 | TTFT / TPOT 门槛 ms | 实测 P99 ms | 整请求 P99 秒 | 样本/秒 | 系统 token/s |
|---|---|---|---:|---:|---:|
| [R1 Server](https://github.com/mlcommons/inference_results_v6.1/blob/6623c6c8bac460c46a8768ac261bc0889c9c7f13/closed/NVIDIA/results/GB300-NVL72_GB300-288GB_aarch64x72_TRT/deepseek-r1/Server/performance/run_1/mlperf_log_summary.txt) | 2000 / 80 | 1006.05 / 76.85 | 1135.41 | 156.23 | 596,944 |
| [R1 Interactive](https://github.com/mlcommons/inference_results_v6.1/blob/6623c6c8bac460c46a8768ac261bc0889c9c7f13/closed/NVIDIA/results/GB300-NVL72_GB300-288GB_aarch64x72_TRT/deepseek-r1/Interactive/performance/run_1/mlperf_log_summary.txt) | 1500 / 15 | 779.19 / 14.72 | 218.48 | 66.42 | 253,506 |
| [OSS Server](https://github.com/mlcommons/inference_results_v6.1/blob/6623c6c8bac460c46a8768ac261bc0889c9c7f13/closed/NVIDIA/results/GB300-NVL72_GB300-288GB_aarch64x72_TRT/gpt-oss-120b/Server/performance/run_1/mlperf_log_summary.txt) | 3000 / 80 | 362.79 / 74.20 | 125.18 | 909.92 | 1,120,710 |
| [OSS Interactive](https://github.com/mlcommons/inference_results_v6.1/blob/6623c6c8bac460c46a8768ac261bc0889c9c7f13/closed/NVIDIA/results/GB300-NVL72_GB300-288GB_aarch64x72_TRT/gpt-oss-120b/Interactive/performance/run_1/mlperf_log_summary.txt) | 2000 / 15 | 332.67 / 14.66 | 27.62 | 511.40 | 669,305 |

R1 的系统 token 吞吐降 57.5%，样本速率降 57.5%。gpt-oss-120b 分别降 40.3% 与 43.8%。服务等级对不同模型的容量影响不同。用交互级接口处理全部异步后台任务，会放弃可用吞吐。

**首字很快，整单仍可能很慢。** R1 Interactive 的首字 P99 小于 0.8 秒，整请求 P99 却超过 218 秒。基准包含长推理输出。客服需再约束输出上限、工具往返、取消与超时，复杂任务可转异步并给出进度。

### 为什么行业数字常差几个数量级

- 生产混合流量。DeepSeek 公布的 2025 年 2 月单日 V3/R1 服务，平均输出速度 20–22 token/s，每 H800 节点解码约 14,800 token/s。6080 亿输入 token 中 56.3% 命中磁盘 KV 缓存，输入吞吐含缓存命中。[生产披露](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md)
- 托管接口。Cerebras 目录给 gpt-oss-120b 标示约 3,000 token/s。目录未给出与上述测试相同的负载、设备数及尾时延条件，适用于筛选供应商。[模型目录](https://inference-docs.cerebras.ai/models/overview)
- 规则差异。可变的[规则页](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)和[配置页](https://github.com/mlcommons/inference/blob/master/loadgen/mlperf.conf)对 OSS 交互 TPOT 曾显示 20 与 15 ms。本表按这份原始日志的 15 ms。质量门槛由模型对应的任务定义，另需验证运营商业务正确率。

## 04　昇腾上最值得先验证什么

**从长上下文预填充和解码显存两个问题入手。** 两类证据都来自 vLLM Ascend 团队，硬件、任务和测量方式与 MLPerf 不同。先按同平台变化判断技术方向。

### 长上下文的首字等待

64 卡 Ascend 910C，单卡 64 GB，预填充与解码分离。R1 W8A8 预填充从两组 DP2 TP8 EP16 改为两组 PCP2 TP8 DCP8 EP16，解码固定 DP32 EP32。下表为文档报告值，未声明 P99，不用作 SLA 承诺。[vLLM Ascend 0.13.0](https://docs.vllm.ai/projects/ascend/en/v0.13.0/user_guide/feature_guide/context_parallel.html)

| 模型及输入 | 原 TTFT | 调整后 TTFT | 降幅 | TPOT 变化 |
|---|---:|---:|---:|---:|
| R1 · 32k | 9.3 秒 | 7.9 秒 | 15.1% | 72 → 74 ms |
| R1 · 64k | 22.8 秒 | 15.9 秒 | 30.3% | 74 → 78 ms |
| R1 · 128k | 73.2 秒 | 46.0 秒 | 37.2% | 82 → 83 ms |
| Qwen3-235B · 120k | 33.9 秒 | 22.7 秒 | 33.0% | 120 → 121 ms |

Qwen 的预填充调整使用 DCP2。对长工单、合同和网元日志，先按上下文分队列，再评估上下文并行。R1 的 64k 示例节省 6.9 秒首字等待，每个后续 token 多 4 ms。仅按两项均值静态推算，约 1,725 个后续 token 就会抵消这项节省，真实分界随排队和批次变化。

### 显存与逐 token 延迟的取舍

32 卡 Atlas A2、64 GB/卡、R1 W8A8、解码 DP32 + EP32、细粒度 TP8、批大小 24。文档列出的四类分片共节约 9.72 GB/卡。其中 o_proj 单独节省 5.8 GB，TPOT 增 1.5 ms。其余三项分别省 1.51、0.90、1.51 GB。空出来的显存是否能兑现为更高并发，还取决于 KV 分页与调度。[细粒度张量并行](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/Fine_grained_TP.html)

### 现场该采哪些量

采集卡型、芯片互联域、CANN 与引擎版本、量化方法、模型校验值、每卡 KV 水位、专家负载偏斜、集合通信耗时和跨机尾带宽。并行策略切换后，保留相同的服务请求、质量门槛、后台训练义务及回退版本。当前 CPU 门禁只验证业务控制，不能补齐这些数据。

## 05　从算子到跨机服务，哪些收益可以借鉴

下列原始研究各有基线，部分属于历史代表性工作。数字用于解释机制与适用条件，不能将不同实验的倍数相乘，也不能把论文的峰值当成当前产品间的差距。

| 技术环节与出处 | 公开结果及证据类型 | 对运营商系统的含义 |
|---|---|---|
| [FlashAttention-4](https://arxiv.org/abs/2603.05451) | B200 BF16 注意力内核最高 1,613 TFLOP/s，较 cuDNN 9.13 最高 1.3 倍 | 先看注意力占整单比例。若只占 20%，加速 1.3 倍仅使整单理论加速约 1.05 倍 |
| [AWQ / TinyChat](https://arxiv.org/abs/2306.00978) | 4 位权重配合融合与打包，相对 Hugging Face FP16 实现超过 3 倍 | 边缘低并发先测质量与设备原生低精度支持。权重压缩不保证 KV 同比例缩小 |
| [vLLM 分页管理](https://arxiv.org/abs/2309.06180) | 早期 vLLM 在近似时延下相对 FasterTransformer、Orca 达 2–4 倍吞吐 | 观察碎片、抢占、重算和缓存水位。长短请求混合时更值得检查 |
| [SGLang](https://arxiv.org/abs/2312.07104) | 结构化生成、Agent 等任务中系统最高 6.4 倍吞吐 | 共享提示前缀、约束解码、工具调用合并评价。按租户与版本隔离缓存 |
| [Sarathi-Serve](https://arxiv.org/abs/2403.02310) | Mistral-7B 单 A100，尾时延约束下服务容量为对照 vLLM 的 2.6 倍 | 分块预填充降低长提示对解码的干扰，须同步核对首字等待 |
| [EAGLE-3](https://arxiv.org/abs/2503.01840) | 最高加速 6.5 倍。SGLang 批大小 64 的吞吐增益为 1.38 倍 | 分代码、中文问答、工具 JSON 跟踪接受长度、验证额外耗时和显存 |
| [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) | 满足双时延目标的每卡请求率最高 7.4 倍 | 预填充与解码分池时扣除 KV 迁移、排队和闲置成本 |
| [Mooncake](https://arxiv.org/abs/2407.00079) | Kimi 真实负载多处理 75% 请求。特定模拟场景吞吐增幅达 525% | 主存与 SSD 纳入缓存调度，考察有效命中、回源时延和训练写盘竞争 |
| [NVIDIA Dynamo](https://developer.nvidia.com/blog/how-nvidia-gb200-nvl72-and-nvidia-dynamo-boost-inference-performance-for-moe-models/) | Llama 70B 性能模拟中，部分时延区间吞吐最高 3 倍 | 借鉴按输入输出长度匹配两池处理速率，拥塞时保留同机路径 |
| [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) | 作者报告全局常驻 HBM 的 KV 约 890 字节/token，约为 V4-Flash 的四分之一 | 稀疏注意力、跨层复用改变容量公式。常驻 KV 与主机持久缓存要分账 |

## 06　如何判断瓶颈在芯片、显存还是网络

对同一设备组、精度、工作负载和批量，设每个有效输出 token 需要 F 次浮点运算、M 字节显存搬运、N 字节经过最拥塞链路。P、B、L 分别为匹配精度的算力、显存带宽和可用链路带宽，带宽统一为字节/秒。[项目上界模型](../campaign.py) · [评估条件](engine-lab.md)

**乐观上界 = min(P/F, B/M, L/N)**　这是三类工作完全重叠时的资源约束。没有跨卡流量时去掉通信项。预填充按输入 token、解码按输出 token、训练按有效步各算一次。异构池按关键路径逐设备、逐链路计算。

### 一组可替换的算例

| 项目 | 假设能力 | 每输出 token 的假设消耗 | 对应上界 |
|---|---:|---:|---:|
| 算力 | 1,000 TFLOP/s | 140 GFLOP | 7,143 token/s |
| 显存 | 3.2 TB/s | 2.0 GB | 1,600 token/s |
| 通信 | 200 Gbit/s | 20 MB | 1,250 token/s |

算例使用十进制单位。若同口径有效吞吐为 1,000 token/s，上界达成率为 80%。只把可用链路翻倍，通信项变成 2,500，瓶颈移到显存，整体上界从 1,250 变成 1,600，只提高 28%。这些是假设参数，量纲可复核，不代表某款芯片实测。

### 何时值得拆分预填充与解码

以传统 GQA 为例。32 层、8 个 KV 头、头维度 128、每元素 2 字节，K 和 V 各一份。每 token 占 2 × 32 × 8 × 128 × 2 = 131,072 字节，8,192 token 正好 1 GiB。假设 200 Gbit/s 链路只有 70% 可用，完整迁移至少需要 61.4 ms。可用带宽减半就要 122.7 ms，尚未加入排队、同步和复制。

仅当节省的排队和计算时间大于未隐藏的搬运与调度开销，且解码和训练时限仍满足，才考虑跨机分池。MLA、量化 KV、前缀复用和稀疏注意力必须改用实际搬运字节。模型加载还需单独计入共享文件系统的冷读与热身。

### 为什么局部优化会失效

[项目回流记录](reentry.md)中，B 机停止等待减少约 137 ms，进程关闭到复核入口的耗时却多约 139 ms，客户总等待只减少约 5.7 ms。两个样本不足以发布。相同原则适用于引擎，最终按整单收益决定是否放量。

## 07　把技术指标换成运营商业务容量

以下按天翼云类运营商设计，均为待客户校准的业务假设。客户资源、流量、成本和承诺期限以授权数据为准。[运营范围](operator-scope.md)

| 业务 | 订单怎样算完成 | 资源决策 | 拒绝条件 |
|---|---|---|---|
| 内部装维与客服助手 | 工单答复正确，首字、逐字、整单时延达标 | 保护小模型短问答，长文档异步分析 | 高优先工单超时或答复质量退步 |
| 外部模型 API | 逐租户核对有效请求、输入输出、错误及取消 | 分服务等级排队，按模型长度和缓存亲和调度 | 某租户受损、重试重复计量 |
| 企业 Agent | 多步工具链成功，权限、结果与费用一致 | 工具等待时释放计算，恢复时校验版本和授权 | 撤权后仍执行、同一工具重复写入 |
| 租赁算力与训练 | 保留卡时兑现，检查点可恢复，计费步不重复 | 保护租约，限制试验流量与跨机写盘 | 影响专属资源、恢复点丢失 |
| 网元、存储及共享文件系统 | 带宽、时延和数据版本满足业务路径 | 同看队列、丢包、读写尾时延与模型冷启动 | 拓扑映射不清或变更权限缺失 |

### 容量与费用算例

假设目标每秒完成 120 个合格请求，平均输入 2,000、输出 500 token。组合负载下，单个八卡副本每秒可同时处理 60,000 个输入和 18,000 个输出 token。按请求长度相近、合格率 88%、预留 25% 估算。所有数字为教学假设。

输入需要 240,000 token/s，输出需要 60,000 token/s。每副本原始能力受较小项限制，min(60,000 / 2,000, 18,000 / 500) = 30 请求/秒。折算后每副本可规划 19.8 个合格请求/秒，向上取整需要 7 个副本，再加 1 个故障备用，共 64 卡。

若每卡小时假设 12 元，合计 768 元/小时，满目标时每千个合格请求约 1.78 元。费用仅含设备。上游网络、存储、主机、人力、空闲和重试按实际账单另核。若现场直接测得合格吞吐，不可再次乘合格率。分离部署则分别配置两池，并检查迁移链路。

### 经营报表该保留什么

按租户、任务和服务等级分别展示合格请求/卡时、每千合格请求成本、失败和取消占比、训练有效步与计量差异。Agent 报告每个成功业务任务的总费用，纳入多轮推理、缓存回源和工具重试。只看 token 数容易奖励冗长输出。

## 08　我们已有的证据与下一次验收

**以下为 12 月 27 日串行订单 52092437509-1（`d004853`）的故障与接管记录。** 还需要取得同条件的昇腾数据，才能回答每台机器卖多少并发、可以节约多少成本。[执行与审核](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52092437509) · [可复算回执](../examples/order-52092437509/delivery.json)

| 环节 | 本轮已观察 | 未覆盖 |
|---|---|---|
| 探查与准入 | Linux 四核、内存和根目录空间、网口计数、主机启动摘要 | 设备控制协议、可用跨机带宽、真实故障域 |
| 调度和训推 | CPU 模型 224 批，896 条命令中 872 条在 50 ms 内返回，输出全部正确 | 昇腾大模型、多节点异构调度与付费云 |
| 动态运维 | Grafana 停顿、备用观测、旧授权拒绝、切换人工、审核回退 | 真实值班人员签批、跨场地控制面切换 |
| 经营闭环 | 4 步训练对账一致，输入 3,584、输出 1,792 token，重复投递未多记 | 客户账单、自动上线、可承诺的成本收益 |

接收端首个结果 P99 为 94.95 ms，整批 P99 为 143.27 ms。6 个迟到批次中，5 个主要耗时在发出之前。最慢一批 237.11 ms，两段计算总共约 1.56 ms。优先查请求排队和执行器调度，不能据此归咎于芯片。

### 只推进一条新的真实链路

1. 让授权脱敏请求贯穿入口、引擎、租约和结算，绑定模型版本、输入输出长度、缓存命中、时延和成本。
2. 采集链路、卡型、拓扑、共享卷冷读与训练进度。资源波动时先调度，保留租户权益和稳定窗口后再考虑试验。
3. 在客户同意后按瓶颈选择一个改动。用相同业务轨迹、预算和未参与优化的留出样本评价。整单质量、尾时延、有效训练量、成本、计费和回退有任一硬约束失败，保留原方案。

### 双层 RSI 的边界

局部提案者可以更换缓存、路由、并行或算子策略。战略层可以改变选题顺序、提案方法和评测设计。固定原始任务、独立审核者和客户硬约束，对照两个提案者改进同一基线的结果。只有留出集上同等预算产生更多合格改进，才支持方法进步的判断。单次提速无法证明持续自加速。[双层评测](held-method.md)

### 复算与追溯

在总控仓运行 `python3 -B operator_entry.py serial` 核对上述串行订单。[最新合成单](operator-entry.md#按原版本复算-52459599721)按自己的提交复算。运行 `python3 tools/inference_frontier.py` 读取固定版本的公开汇总表和四份性能日志，输出带来源链接的 CSV。记录使用每个场景的原始系统吞吐，展示值按需四舍五入。[复算工具](../tools/inference_frontier.py) · [数据表](inference-frontier.csv)
