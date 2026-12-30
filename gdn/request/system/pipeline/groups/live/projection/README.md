# 三组跨页读出到 A2 归一化和输出投影

入口为 GitHub 双架构工作流 `gdn-live-projection.yml` 的 `project_live.py`。
沿用[四组输入](../README.md)的两步请求、真实整理和迁移核。逐组取首层这一轮刚写出的
递推结果，门值直接取同一行合成 QKVZ 的后 4096 项。将消费端补丁、迁移核与七文件输入补丁
放在同一个插件目录，核对最终版 TileLang 绑定与生成代码指纹。

每步每组把同一份读出交给原始 Triton 适配器的 LLVM 19 主机版本和最终版 TileLang AIV 的
同步 C++ 模型。两路分别通过上游非散射投影调用，使用相同的合成 BF16 权重和独立输出缓冲。
最低验收为六个读出和跨页回执相符，六次候选均实际命中，没有静默回退，归一化和 2560 维
投影逐字节一致。任一差异在回执中定位并阻断通过。全注意力仍只核验表与槽。
每个组计算自己的首层，不把三个并列样本当作完整网络。投影最大通道不代表词表 token。
只验证 CPU 同步模型的输出和调用顺序，不能判断真机舍入、异步完成或执行时间。

## 结果与可达性

[GitHub 52683979530](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52683979530)
的 [Arm 回执](evidence/aarch64/projection.json) 和 [x86 回执](evidence/x86_64/projection.json)
各自记录了十个插件文件的组合指纹。每台机器上六次原版对照和六次候选全部进入预期入口。
Z 视图的首偏移是 8192，行距是 12288。每台机器 24,576 项 BF16 归一化和
15,360 项 BF16 投影与本机原版完全一致。12 个 AIV 任务共通过 24 对事件及写回后销毁的同步检查。
本次使用最终版解码核，64 行预填充的最终设备代码不在这次回放范围内。

**FULL 回放不会重新选择这份 TileLang 绑定。**
[主循环](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/model_runner.py#L2297-L2317)
每步在图外准备输入。FULL 模式调用
[Ascend 图管理器](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/aclgraph_utils.py#L131-L174)。
普通图和带更新任务的分支都到达[父类的 replay](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/cudagraph_utils.py#L629-L642)。
[捕获时的 forward](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/cudagraph_utils.py#L549-L562)
会在[绑定器](../../../../../norm/tile/reserve/vector/consumer/binding.py#L65-L73)拒绝捕获流时选回原 Triton。
最终绑定只更新源码指纹，保留该限制。预热期间即使命中 TileLang，也不能据此推断它进入了捕获图。

本次在 CPU 上显式接入同步回调，证明前后端数据能交接。上机时将 FULL 图外输入与
图内 Triton 归一化单独验收。TileLang 只安排在明确执行模型前向的非捕获路径，
不为验证它而关闭实际生产中的 FULL 模式或绕过流检查。
