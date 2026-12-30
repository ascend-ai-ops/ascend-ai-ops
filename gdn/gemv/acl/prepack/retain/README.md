# 跨单行解码保留 Arm 预填充权重

## 入口与最小验收

固定 [vLLM 处理器](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/csrc/cpu/dnnl_helper.cpp#L401-L481)
和[混合 MLP](../reorder/README.md)。GateUp、SwiGLU、Down 在同一线程依次执行
64 行、15 次单行、再 64 行。两端按各自机器的相同输入、相同 primitive 配对。
Arm 两组都启用已验证的 NEON 布局直转，候选另外保留首次预填充的实际 oneDNN 内存。
分别校验全部 17 步的投影、激活、最终输出及物理权重摘要。返回时两个处理器必须重新使用
原始预填充地址，保留字节归零，不能通过省略原有矩阵乘达成。
只有所有条件和指定布局都命中才对 Arm 计时。
x86-64 在真实非 ACL 处理器复跑相同请求，要求宏开关不改变目标文件和同机输出。

## 为什么选择一次往返

[构造函数](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/csrc/cpu/dnnl_helper.cpp#L401-L428)
只使用原始权重生成处理器独占的打包区，调用者可随后释放原张量。
[执行函数](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/csrc/cpu/dnnl_helper.cpp#L441-L481)
每次向 oneDNN 查询实际布局，按需替换权重，结尾等待流执行完成。
同类处理器共享 primitive，权重不能放进这一层共享缓存。每个处理器独占一个
[Slot](ArmPrefillSlot.h)，仅共享原子字节计数器。

- 只支持不可变 BF16 权重、无偏置、连续 K、指定两组维度、串行调用、单线程 OpenMP、
  AArch64 NEON 和 ACL。构造探针 M=128 不触发保留。
- M=64 成功执行后，在前往 M=1 的 `BA4b4a → BA16a32b2a` 转换前，
  复制 oneDNN 内存的所有权句柄。继续使用现有 NEON 直转生成解码布局。
  所有权复制不搬运权重。额度不足时继续原路径。
- 回到 M=64 时核对保留对象的完整描述符，再把它移回实际权重参数。
  解码版本随替换释放，额外保留字节归零。每次往返仍需一次前向转换。
  其他形状、失去适用条件或 C++ 异常会放弃保留。处理器析构也会清理。
  若只解码且未销毁处理器，保留对象可一直存活，不能把一次往返理解为有超时回收。
- 模型热更、LoRA 合并、原位改权重或业务替换权重时必须在停用后销毁旧处理器，
  重建包含新权重的处理器。没有版本通知时不可用于动态权重。
  不能跨线程同时调用同一处理器。与原实现一样，运行时参数和暂存区会变动。
  本次仅模拟串行，未验证多线程、跨 NUMA 或 fork 后复用。

## 内存账本

下表只计两个投影持有的 BF16 权重和替换时仍然存活的旧打包区。
不含调用者的原始权重、激活、allocator 碎片、primitive 暂存或工作区，不能当作 RSS。
GateUp 90 MiB，Down 45 MiB。两版常态均持有 135 MiB 活跃权重。

| MLP 两处理器的持有量 | 原 NEON 直转 | 候选命中两层 |
| --- | ---: | ---: |
| 64 行稳态 | 135 MiB | 135 MiB |
| 首次换形过程峰值 | 225 MiB | 270 MiB |
| 15 次单行之间 | 135 MiB | 270 MiB |
| 返回 64 行过程峰值 | 225 MiB | 270 MiB |
| 返回 64 行后 | 135 MiB | 135 MiB |
| 每轮重排的逻辑写入 | 270 MiB | 135 MiB |

额外持有额度固定为每份已加载扩展 135 MiB，无全局权重表，先到先得。
在单进程只加载一份扩展时，所有处理器最多共享这一额度。多个进程或多份独立动态库各有额度，
P 个进程各一份时上限合计 135 × P MiB。额度不含正常换形的短暂分配，其他处理器仍可能
在额度用满时为直转分配目的内存。若内存压力超过节省的返程成本，保留原 NEON 方案。

## 构建和证据

依次应用 [blocked.patch](../reorder/blocked.patch) 与 [retain.patch](retain.patch)，
将 [ArmBlockedReorder.h](../reorder/ArmBlockedReorder.h) 与 [ArmPrefillSlot.h](ArmPrefillSlot.h)
放进 `csrc/cpu/`。沿用[原编译约束](../README.md)，保留第三方许可。
候选默认关闭。需给全部引用处理器类的翻译单元统一定义
`VLLM_ARM_BF16_BLOCKED_REORDER=1` 和 `VLLM_ARM_BF16_RETAIN_PREFILL=1`，
重新构建整个 CPU 扩展。新成员改变类布局，禁止混用不同开关的对象文件。
回退时去掉第二个开关，重新构建并重启。实验脚本在两套动态库间严格隔离和对照。

[工作流](../../../../../.github/workflows/gdn-retain.yml)调用 [构建入口](build_retain.py)
和[验收入口](retain.py)。`original` 指已启用 NEON 直转的版本，`candidate`
再启用保留。两组共享同架构编译的 oneDNN。核对构造、两次换形及解码末尾的物理字节，
两组都应只在构造时看到两条 oneDNN 重排日志。非计时进程额外验证额度竞争，
第一个 GateUp 持有 90 MiB 后，第二个 GateUp 应沿用原路径。中途析构时计数归零。
`*-held.json` 记录逐次额度、相对地址和提前释放，`retention.json` 记录验收状态。
复用[原计时方法](../reorder/handoff.md)，双进程绑定同一核心，交替九组。
`arm_dispatch_unmatched` 只表示没有确认目标分派，不接受性能结论。x86 只测功能回退。
GitHub Arm 的结果不能替代鲲鹏实测。上机前必须核查指令集、真实 oneDNN 分派、重复换形频率、
常驻时间和可用内存。仅在单请求单线程混合形状且额外内存可接受时才值得复测。

## 验收结果

[GitHub 52662719662](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52662719662) 的
[N2 九组记录](evidence/aarch64/retention.json)全部同向。每轮墙钟中位数分别为
360.25 和 301.55 ms，逐对计算降幅的中位数为 16.16%。配对节省中位数为 59.46 ms，
其中返回预填充这一步的配对节省中位数为 46.03 ms。两个中位数分别计算，不做加和。
[非 ACL 对照](evidence/x86_64/retention.json)未保留额外内存。
本次基线已经做了直转，不应叠加前次相对通用路径的降幅。此次仅两份处理器命中，
不能按模型层数乘算收益。
