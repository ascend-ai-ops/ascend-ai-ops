# GDN 短序列门控的原生调度

## 入口与最低验收

入口为 GitHub Actions 的 `gdn-cpu.yml`，只在 GitHub 托管的 Linux x86-64 与 AArch64 上做实验。一次输入是投影得到的 a、b 与每头的 A_log、dt_bias。以 64 行、32 头的图外 prefill 为主，另查尾行和单行。两条链路交叉核对。

1. 用锁定的 vLLM-Ascend 实际入口运行 Triton CPU 解释器，对比原网格和按行重排的补丁。核对每个位置的 g 与 beta，包括调用者索要原始 b 的分支。
2. 真实 CPU 张量进入 Triton-Ascend 热绑定和 C++ 特化，测试驱动把当次参数交给 TileLang 生成的 CPU 门控。下游用 g、beta 更新递归状态并读取输出。两套不同地址交错，防止误用上一批。先核对门控、读取值及末态，再比较同一机器相同计算下的热路径，分别保留 CPU 和墙钟。

两种架构都要报告实际处理器、版本、输入、输出误差、工作划分和回退情况。任一错误或缺一台机器，均不把候选列为已验证。计时不能证明真实鲲鹏 920 或昇腾加速。当前不连接 NPU，不改服务默认路径，不调用暂停中的推理仓。

## 理论判断

上一轮 910B2 的 64 行样本每次 prefill 有 24 个门控，设备时长合计约 0.382 ms。联合 Q/K 的另一轮 profile 中 24 次门控调用约 5.04 ms，含主机和探针成本，两个数字不能相加。优先检查图外绑定和短批分块。图内 replay 没有相同的逐层 Python 下发。

锁定的 [vLLM-Ascend 源码](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/ops/triton/fused_gdn_gating.py) 新增了原始 beta 输出。原调度每个 program 负责至少 64 行，内部每次处理 8 头。以 48 个可用向量核为例，64 行只有一个 program 有有效行，另外 47 个没有有效输出。它们仍可能读取按头索引的权重。统计逻辑 tile 和掩码，不把它们换算成物理核利用率、总线字节或加速比。

[Triton-Ascend 热绑定](https://github.com/triton-lang/triton-ascend/blob/89e4bfea95e050244baa9240811e497c7df1461b/third_party/ascend/backend/block_batching.py) 已经复用缓存键，仍逐张量回到 [C++ 特化](https://github.com/triton-lang/triton-ascend/blob/89e4bfea95e050244baa9240811e497c7df1461b/python/src/specialize.cc)。对前六个连续张量参数，在不需要地址对齐特化且使用原生策略时，可将相同类型与 dtype 的检查合并。标量、编译模式、绑定器、内核缓存、hook 和流仍由原路径处理。不得复用历史数据地址。
