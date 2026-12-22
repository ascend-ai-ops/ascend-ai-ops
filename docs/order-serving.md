# 从托管订单到推理部署

[Ascend Serving](https://github.com/ascend-ai-ops/ascend-serving)负责把已授权的服务请求转换为部署或端点接入计划。总控仓持有策略、审核和证据。引擎和设备仓继续维护后端适配。客户保留身份、计费、镜像和发布审批权。

## 什么时候需要新建推理实例

| 运营商业务 | 首选路径 | 验收和成本 |
| --- | --- | --- |
| 内部助手已有模型服务 | 按模型和租户复用批准的 HTTPS 端点，返回凭据引用 | 生成零个 Kubernetes 对象。仍需验证本地身份代理、数据域、接口限流与按量费用 |
| 政企专属模型 | 生成独立命名空间内的 Deployment 和 ClusterIP Service，模型卷只读 | 使用已有集群和接入网关。预留原版本及保底容量，负载剧烈变化时暂停发布。待核实客户镜像、设备插件、卡型与网络 |
| 租赁算力 | 按合同确定托管边界 | 自管订单不进入代部署。托管订单须先确认租约、批准版本和计量归属 |

比较相同请求量下的 API 费用、保底容量、权重存储、跨域流量以及换版期间双份实例成本。未获得客户价格和流量分布，尚不能判定哪种方式成本更低。

[天翼云模型服务指南](https://www.ctyun.cn/document/11060230/11060258)区分预置和自定义模型，并提供调用与资源监控。[NVIDIA Dynamo 文档](https://docs.nvidia.com/dynamo/v1.3.0/getting-started/introduction)展示可组合的路由、引擎和容量规划职责。我们将路由优化、KV 缓存、预填充与解码拆分留作后续可选能力。部署仓使用独立实现，未引入竞品代码或运行依赖。

## 三类证据的边界

1. [托管订单实测](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/51077227292)在同一隔离环境运行 Ray、微型模型、Prometheus、Grafana 和 SQLite 工单。共 760 条推理，批次 P95 3.026 毫秒，8 条合成告警按时完成。两次采集中断后，即使主监控恢复，冻结未解除仍阻止训练和工单。独立审核后人工模式继续阻止自动写入。回退到原版本并恢复自动模式后，旧请求保持挂起，原先丢失回执的工单查证后只确认一次，旁路项目未被阻断。有效训练共 4 步，第 1 和第 5 代授权分别提交两步。模拟账单先把第 3 步误记给旧进程，补入新进程记录后仍须冲正旧流水。重复投递冲正不会重复扣减。[原始回执](../examples/order-51077227292.json)下载时核对 ZIP 摘要 91f8e2a9ee5c9d538d1f307db49fa00f4addab76c484280f4bc571a33f84a125。
2. [首次部署](https://github.com/ascend-ai-ops/ascend-serving/actions/runs/51101657692)在 GitHub 临时 kind 集群中固定切回稳定版。[第二次部署](https://github.com/ascend-ai-ops/ascend-serving/actions/runs/51105496110)以故意出错的 CPU 分类器测试质量判定。健康检查已通过，报修却被分为账单。业务探测触发回滚，原服务重新返回报修。未执行 vLLM 或 SGLang 的昇腾镜像。
3. [跨仓复核](../serving_bridge.py)从前述订单回执读取七个策略状态，用锁定版本的部署编译器分别重放自建和复用路径。冻结、接管、监控恢复、仅完成安全审核四个状态均须阻止两条路径。其余三个状态仅生成供审核的计划。该桥接采用离线回放，没有把实时客户流量接入测试集群。

## 后续联合验收

按项目传递不可复用的短期部署授权，执行前重新核对资源和预算。先用候选私有端点检查模型输出，再按有限比例切流，验证告警、连接排空、回滚耗时和租户隔离。模型 API 与客户计价方式需单独验收。

```sh
python3 -B -m unittest test_order_flow
python3 -B control.py --inventory --repo ascend-serving
python3 -B order_review.py examples/order-51077227292.json ddd56d3f131496dfea869ee2b0b461217b002cea 51077227292-1
```
