# 团队关联仓与组合复测

公共生态见[上游清单和两条复测路线](upstreams.md)。RSI-Harness 只负责固定模型下训练和评测 Harness。它的 Docker 兼容验证只涉及该实验所用的沙箱。

总控 [ascend-ai-ops](https://github.com/lsjfy-open-com/ascend-ai-ops/tree/codex/platform) 维护[版本清单](../platform.lock.json)、[变更影响范围](../portfolio.py)与脱敏验收记录。2026 年 12 月 21 日登记 10 个团队关联仓。其中 1 个有已验收的 CPU 基线，1 个暂停，8 个固定公开分支快照。仓库有独立生命周期，进入清单不会获得部署、训练或发布权限。

## 按业务责任找仓库

| 责任 | 仓与固定版本 | 变更后核对 | 当前证据范围 |
|---|---|---|---|
| 调度、设备与训推 | [ray-ascend](https://github.com/lsjfy-open-com/ray-ascend/tree/17a96663801503e9ecc458a6c31462a819ef40d4) | Ray 环境、Actor 身份、工具租约、训练版本 | 私有 codex/site-harness 的 [CPU 基线](https://github.com/lsjfy-open-com/ray-ascend/actions/runs/50637177030)。分批解码 575285d 仍是候选 |
| 跨引擎评测 | [inference-rsi](https://github.com/lsjfy-open-com/inference-rsi/actions/runs/50563853661) | 只保留 9d7c7e5 的历史索引 | 暂停。禁止取源码、调度或以新清单解除限制 |
| 任务、工具与策略 | [RSI-Harness](https://github.com/lsjfy-open-com/RSI-Harness/tree/c62a2eeb615eef61f4b55f13426370a3aa384afe) | 固定模型，复测电信任务、候选筛选、封存留出集与沙箱接口 | 脚本模型本地复跑两次。历史 [x86 和 Arm 作业](https://github.com/lsjfy-open-com/RSI-Harness/actions/runs/46339671946) |
| 沙箱制品 | [RSI-Infra](https://github.com/lsjfy-open-com/RSI-Infra/tree/ab4a9e704b10941ab58b7289c2bb5202ae07ff6a) | 将 v0.4.1 包与 Harness 的 Docker 使用方配对，复核生命周期、隔离和清理 | 已核对 Git LFS 指针与脚本。历史 [Docker 作业](https://github.com/lsjfy-open-com/RSI-Harness/actions/runs/46339671946/job/141588097732)使用测试负载 |
| 昇腾推理引擎 | [vllm-ascend](https://github.com/lsjfy-open-com/vllm-ascend/tree/6fd6ea161b904ee4b379f6a18bc29d3e076cf25a) | 复测插件、模型精度、算子与服务时延 | 团队 fork，记载[上游](https://github.com/vllm-project/vllm-ascend)，尚无本组合实机结论 |
| 图下发实验 | [vllm-ascend-dispatch-ab](https://github.com/lsjfy-open-com/vllm-ascend-dispatch-ab/tree/bc2f051b79034da94a8a7554731bc61d982ecd8b) | 核对目标源码版本、主机调用开销和 A/B 条件 | 主机模拟参考，不能跨版本沿用性能结论。保留原实机暂停 |
| 模型精度 | [hif4-nvfp4](https://github.com/lsjfy-open-com/hif4-nvfp4/tree/7de4d376be1ad0141662af1404f4b6542c3634c4) | 同一权重、输入和误差口径下复测两个引擎 | 量化适配研究。未切换生产精度 |
| 模型与知识分发 | [ub-p2p-model-distribution-study](https://github.com/lsjfy-open-com/ub-p2p-model-distribution-study/tree/f7e6f284fc07aef838abc97427a5f738358f9f20) | 分开验收传输耗时、加载、服务就绪与训练恢复 | 方案研究。未接管真实链路 |
| 多租户授权 | [K8S_Keycloak_DCPE_ShardingSphere](https://github.com/lsjfy-open-com/K8S_Keycloak_DCPE_ShardingSphere/tree/82124d18aee78a2cec609983278c7520007bf921) | 核对身份、数据域、隔离与业务回放权限 | 部署方案参考。客户授权须现场单独核定 |
| 容器环境 | [AI-guardrail-web](https://github.com/lsjfy-open-com/AI-guardrail-web/tree/3b6d175fa59bdd9a15b60180f19900f12ce4984a) | 比较镜像、运行时、挂载、启动与回收 | 昇腾 Docker 构建参考。未构建镜像或接入审核模型 |

8 个配套仓均以团队 GitHub 账号下的 main 提交、仓库 ID 及用途锁定。研究与部署资料只触发相关评估，不能成为生产环境的强制依赖。总控仓公开，Ray 团队开发仓保留权限限制。外部 SGLang、MindSpeed-RL、CANN 等仍按[供应链准入](AI-Ops.md)管理。尚未选择独立的 AgentRL 实现。Ray 的微型模型训练、表格任务 Harness 与电信 RSI-Harness 分别保留自己的评测口径。

## 一次变更如何传递

1. **发现变化。** 可选的 watch.py 仅向 GitHub API 读取登记的公开仓身份、main 引用与根目录元数据，检查仓库转移、归档、上游变化和根目录 PAUSE。只读，不用凭据。网络失败、限流、暂停或身份异常均列为待核。退出码 0 表示所查版本一致，1 表示有新提交待复测，2 表示存在待核项目。它不自动改锁、下载 LFS 包、运行子仓或启动 Actions。
2. **划分影响。** 例如 RSI-Infra 提交变化，先复核 RSI-Harness 对应制品，继而对沙箱、调度、训练和引擎列出评测项。多个来源取并集并按依赖排序。repository_reviews 列仓级复核对象，review_only 列允许讨论的组件，blocked_by_pause 单列推理评测及依赖它的回放。所有列表仅用于规划。
3. **分别取证。** Harness 的脚本测试只验证控制流。Docker 历史运行只覆盖其配对环境。本地脚本核对固定 Git 对象与制品指针，不下载内容，不能证明本机已经运行容器。Ray 归档另按负载、版本和执行节点复核。没有同一任务、预算、租约和时间窗，不得合并计分。
4. **升级或退回。** 委托人确认许可、审批范围与回退版本。维护者在评审分支同时变更清单与受影响证据。供给方或使用方任一版本改变，都要更新配对依据。评审未通过时继续使用原组合。清单 v2 与控制代码成套回退，v1 仅识别两个原仓。回退不能恢复已撤销的操作权限。

### 离线清单、变更影响与候选验证

在总控仓执行。前四条只读取总控仓内文件。最后一条只读取已在本地的两个 Git 仓中的固定对象，HARNESS 和 INFRA 分别指向其仓库根路径。

~~~sh
python3 -B control.py --inventory
python3 -B control.py --repo RSI-Infra
python3 -B control.py --repo vllm-ascend --repo hif4-nvfp4
python3 -B control.py --batching --repo RSI-Harness
python3 -B sandbox_link.py "$HARNESS" "$INFRA"
~~~

### 主动检查公开仓版本

~~~sh
python3 -B watch.py
python3 -B watch.py --repo RSI-Harness --repo RSI-Infra
~~~

总控仓的 GitHub 工作流仅运行离线回归。公开仓版本扫描由本地明确发起，单次全量最多 24 次元数据请求。私有仓继续使用各自既有的分支、暂停和用量检查。

### 复算 RSI-Harness 的离线电信任务样例

需要已在本地的固定版本 Git 对象和 Python 3.12。将 `HARNESS` 指向 RSI-Harness 仓库，`ADAPTER` 指向总控仓的 harness_receipt.py。使用独立临时目录，原仓只读取。

```sh
set -eu
commit=c62a2eeb615eef61f4b55f13426370a3aa384afe
out="$(mktemp -d)"
export GIT_NO_LAZY_FETCH=1 GIT_OPTIONAL_LOCKS=0
git -C "$HARNESS" archive "$commit" platform/rsi_harness | tar -xf - -C "$out"
cd "$out/platform"
python3.12 -B -S -m rsi_harness.cli dataset --out data --preset small --seed 0 >/dev/null
python3.12 -B -S -m rsi_harness.cli smoke --dataset data --run-dir run --allow-underpowered --trace-mode sanitized >/dev/null
python3.12 -B -S -m rsi_harness.cli report --run-dir run >/dev/null
python3.12 -B -I "$ADAPTER" data/manifest.json run/report.json --commit "$commit" >"$out/harness.json"
```

只对比 `$out/harness.json` 与 `examples/harness.json`。原始工作目录保留在本机。适配器只读取清单和报告，检查合成任务文件指纹、脚本模型标识、数据分割、候选选择和留出测试记录，再导出汇总。来源由运行方固定，收据不能独立认证来源。

训练、验证、留出测试、回归各有 57、44、44、22 项。两个候选各有一个被接纳和拒绝。留出测试 44 次，基础设施错误 0 次，未报告答对数量。验证集 44 项低于基准率 0.5 下的参考需求 393 项。本次仅验证合成任务的脚本模型流程，不支持推断真实模型收益、生产准入或硬件表现。
