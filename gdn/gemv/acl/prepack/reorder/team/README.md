# Arm 双向权重重排的三线程交接

## 业务入口与验收

复用[两层稠密 MLP](../../retain/layers/README.md)的实际 CPU 浮点注册和 dispatch。
固定版 vLLM 的两个 TP1 Qwen3MoeMLP 各自持有 GateUp 与 Down 处理器，
一次 64 行预填充、一次单行解码、再回到 64 行。第一层的输出必须原样成为第二层输入。
每次切换只能用新旧两个物理区，不保留另一种格式的副本。
旧的[单线程实现](../README.md)在三线程配置会回到 oneDNN，
这是本轮的基线。使用合成 BF16 数据，不加载检查点。

1. 两边各创建四个真实处理器。记录十二次投影的输入、输出、真实描述符、
   已打包物理字节摘要和 oneDNN 执行日志。相同主机上的候选与基线必须逐次一致。
   对无 ACL 的 x86-64 原路径，只核对输出及守卫，不计时。
2. 只有 Arm 实际命中两种指定布局、八次切换重排都被替换，且 MatMul 实现
   和首次打包均未改变，才进入计时。若分派不同，报告未命中，不强制选择布局。
3. 同机两进程使用同一组三个逻辑 CPU，固定 OpenMP 静态分配及被动等待。
   各预热一轮，交换先后做八对，定时区不启用 observer 或 verbose。
   记录两次形状切换、整轮墙钟及计时外的最终张量摘要。禁止外推多请求服务或鲲鹏实机。

## 工程安排

沿用 [blocked.patch](../blocked.patch) 和 [ArmBlockedReorder.h](../ArmBlockedReorder.h)。
把原头文件放在固定 vLLM 的 `csrc/cpu`，再应用 [team.patch](team.patch)。
两侧共同定义 `VLLM_ARM_BF16_BLOCKED_REORDER=1`，仅候选另定义
`VLLM_ARM_BF16_REORDER_TEAM=1`。移除后一个宏并重建即可恢复此前单线程版本。
无需缓存补丁。上游许可见 [vLLM](../../../../../LICENSE.vllm)。

依据两个[物理偏移公式](../README.md)，每个 32 列带在两种布局都占用连续的
`32*K` 个 BF16 元素。对 576 个或 80 个列带做 OpenMP 静态工作划分，首地址增加 `2*K*列号` 字节。
相邻列带不重叠，最后一带恰好到达分配上界，原来的 NEON 内核无需改变。
即使运行时缩小实际线程组也能覆盖所有带，包括 80 不能被三整除的情况。
保留原嵌套保护，动态组或超出已验线程数时回到 oneDNN。

[绑核入口](run.py)从固定检出加载 [OMPProcessManager 原类](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/utils/ompmultiprocessing.py#L25-L306)。
使用实际 lscpu、进程亲和性、单 NUMA 节点和 TP1 配置替代完整平台初始化，
由原类选择 auto 核列表并为子进程设置线程数与 GOMP_CPU_AFFINITY。
四核 Arm 应保留一个核，x86 按实际 SMT 选择。构建适配补丁仅在 CI 工作区生效。
实测限定在这组拓扑，未运行完整 worker 和模型加载。
