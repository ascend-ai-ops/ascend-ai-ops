# 两层稠密 MLP 共用 135 MiB

## 入口及验收

[工作流](../../../../../../.github/workflows/gdn-retain-layers.yml) 在 GitHub 的 Arm 和 x86 CPU 上分别运行。
在同一进程中依次执行两层独立的 Qwen3MoeMLP，前层 Down 的输出直接交给后层 GateUp。
先让两层都处理 64 行，再都处理 1 行，最后重放最初的 64 行。每次返回 2560 列 BF16。
仅用三步观测一次往返。未加载真实检查点、注意力、残差、调度器或完整服务，不计时。

[构建](build_ops.py) 复用[单层](../README.md)同一版本的 oneDNN、工作区及两版处理器目标文件。
分别链接 [原生浮点入口](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/csrc/cpu/dnnl_kernels.cpp#L497-L594)
和[四个原始注册](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/csrc/cpu/torch_bindings.cpp#L747-L767)，省略无关的量化内核。
保留上游检出目录中的许可。两个进程各加载一个版本，均不链接旧的 C 驱动。

[调用方](caller.py) 从固定提交提取 MLP 构造、前向、两类投影前向、未量化方法、CPU 分派、激活和
[原始句柄封装](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/_cpu_ops.py#L879-L922)。
用 TP1 模块外壳和独立随机权重代替分布式组、参数加载与量化插件，使用 CpuPlatform 的 CPU 分支。
先加载库再执行原版支持探测。找不到注册、回退到普通线性层、算子调用缺失均使验收失败。

[观察器](verify.py) 在 PyTorch 实际分派 onednn_mm 后检查 12 次投影的形状、输入和输出摘要。
要求两版逐项一致，首尾预填充一致，四个独立句柄次序不变。
[原生只读接口](inspect.cc) 返回权重描述符、打包区地址、缓存容量、线程和保留额度。
仅记录进程内地址编号。释放后分配器可能重用地址，单独的地址相等不能证明命中。

| 每步完成指定投影时的 Arm 候选额外保留量，MiB | 第 1 层 GateUp | 第 1 层 Down | 第 2 层 GateUp | 第 2 层 Down |
|---|---:|---:|---:|---:|
| 首次 64 行 | 0 | 0 | 0 | 0 |
| 单行 | 90 | 135 | 135 | 135 |
| 返回 64 行 | 45 | 0 | 0 | 0 |

两层均须实际选中 BA4b4a、BA16a32b2a、BA4b4a，线程和打包大小满足守卫时，
除表中额度外，第一层返程还须恢复两份原始地址。第二层在额度已满时继续普通转换。
基线和非 ACL 对照始终占用零保留额度。产物 `original.json`、`candidate.json`
记录逐次调用。`layers.json` 的 `arm_dispatch_unmatched` 表示未证实目标布局或线程条件，
`non_acl_control` 仅确认非 ACL 路径。两者均不能作为 Arm 命中证据。

## 为什么否决扩大范围

固定[4B 形状](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/tests/e2e/pull_request/two_card/lora/test_qwen35_4b_multi_lora_mtp_aclgraph.py#L31-L36)
有 32 层、隐藏宽度 2560 和中间宽度 9216。[CPU 分支](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/models/qwen3_5/__init__.py#L47-L59)
为[所有稠密解码层](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/models/qwen3_5.py#L165-L179)
创建[两份无偏置投影](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/models/qwen3_moe.py#L101-L133)。
不含视觉或推测分支，TP1、PP1、未量化 BF16 时，逻辑行主序权重分别为
`[18432,2560]` 和 `[2560,9216]`。加载后将转置视图交给 oneDNN，步长为 `[1,K]`，
缓存容量 32 指每类可复用的矩阵乘 primitive 数量，权重仍由 64 个处理器独立持有。

假设 32 层都出现相同转换且每份打包无填充。常态合计 4320 MiB。
各层在同一轮解码期间都要保留旧布局才能免去返程，轮换或 LRU 无法突破总字节上限。
135 MiB 只能覆盖一对或三份 Down，最多避免 4320 MiB 返程写入的 1/32，
合计 8640 MiB 双向逻辑写入的 1/64。保留后稳态 4455 MiB，其他 GateUp 换形时
还可短暂增加 90 MiB 至 4545 MiB。这里只算 MLP 打包区，未含激活、工作区、分配器和其他层。
每进程一份扩展时预算逐进程累加。否决按层放大单层的时间收益，也不据此增加常驻预算。

## 真正的服务门槛

- [分派入口](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/layers/utils.py#L789-L928)
  要求 CPU 上的二维非 meta 权重。ZenTorch 或小矩阵 AMX 可提前接管，目标 Arm 大矩阵不符合这两项。
  扩展缺失或 handler 创建抛出 RuntimeError 会回退。量化路径另行分派。TP 分片、其他形状、
  未启用补丁、其他打包布局或多线程即使进入 oneDNN 也不会命中本次保留。
- [默认绑核](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/envs.py#L966-L978)
  为 auto。[子进程](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/utils/ompmultiprocessing.py#L74-L124)
  按核列表长度设置 OMP_NUM_THREADS，单独在父进程指定 1 通常不足以复现。本轮显式限制一个线程。
- [固定完整 CPU 依赖](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/requirements/cpu.txt#L8-L10)
  要求 Torch 2.14。这里沿用已验证 ACL 版本的 2.10 CPU wheel，仅加载浮点子集。
  2.10 缺少完整 Arm 平台[扩展选择](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/platforms/cpu.py#L734-L770)
  使用的 torch.cpu.get_capabilities，不能据此声称已跑通完整 worker。
- [Ascend 插件](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/platform.py#L107-L117)
  使用 NPU 的 PrivateUse1 分派。鲲鹏作为 NPU 宿主不会自动将这些矩阵乘交给 vLLM CPU 处理器。

## 双架构回执

[GitHub 52668208592](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52668208592)
证实 [AArch64](evidence/aarch64/layers.json) 的保留量按上表变化，四个处理器中仅两个
恢复预填充布局。第二层继续直转。[x86](evidence/x86_64/layers.json) 保留量始终为零。
两端各自 12 次投影输出完全匹配。这里未测吞吐。
