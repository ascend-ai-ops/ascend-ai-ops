# 合并核相对 V2 原版的主机成本

## 入口、交接与验收

复用 [GitHub 52671027818](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52671027818)
同架构的[单行输入和提交签名](../evidence/index.json)。从 V2 模型状态的
`prepare_attn` 进入 FULL 模式，固定活动请求行 2、位置 64、物理状态页 3、两组 2048 项槽位。
沿真实 AttentionGroup、公共元数据和 GDN 主机构造器，取出卷积索引、递推索引、边界和长度。
只测原版与[合并版](../../aligned.patch)。不调用独立图输入分支，不重跑模型和请求。

两路各经发布版 triton-ascend 3.6.0.post3 主机 JIT 提交一次。原版提交对齐核，再在 CPU
上实际执行 PyTorch 同步操作。合并版提交一个标量核，承担全部额外判断和参数传递。
计时外按提交指针还原设备结果，检查两路状态号均为 3，边界与长度均为 `[0, 1]`，
原始缓冲地址、尾部、提交签名、非空写入次数与上次记录一致。计时内两个 JIT 终点均为空。
固定一份批次，保留已验证的对齐页。原版每次调用都写图缓冲，合并版不执行设备端写入。

## 原版边界

[原版 host.build](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn_attn_builder.py#L1918-L1938)
转到 [base.build](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn_attn_builder.py#L1353-L1366)。
[固定图的状态号和边界](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn_attn_builder.py#L211-L267)
各复制一次。保留状态尾部空切片的 `fill_` 调用，它不写有效元素。
[通用元数据](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn_attn_builder.py#L740-L766)
在[长度计算](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn_attn_builder.py#L194-L208)
中复制首边界并调用一次 `torch.sub(out=...)`。

上一轮关闭图输入开关仍有一次开关判断、多余的局部赋值和传参。这次使用经
[原版 SHA-256](../../../pin.json) 校验的 base.build，核对构造器文件其余函数和类的语法树，
移除独立图输入开关和帮助函数。保留[原有 CPU 环境适配](../fixture.py)，只装载目标 GDN 组。
沿用 [vLLM 及 Ascend 插件许可](../../../../../../../../LICENSE.vllm)。

## 如何读数

两路各预热 32 次，用 8 对交替顺序窗口，每窗 256 次。`original.json` 给出每调用线程 CPU 时间、
墙钟时间和配对差值。令 `D = median(合并时间 - 原版时间)`，单位为 ns。
`break_even_correction` 保留 D 的符号，`required_recovery` 为 `max(D, 0)`。
若换真机后原版与合并版相对本测量的耗时变化分别为 U、J，合并版持平条件为 `U - J = D`。
D 为正时需要回收这部分额外成本，D 为负时已有同等余量。该关系只针对同一主机计时边界。
U 包含将同步 CPU 操作替换成真实设备调度的变化。不能把 D 解释成四次 NPU 提交的耗时或将它
平分到四个操作。此处没有测 CANN 队列、设备核、图回放或整机吞吐，GitHub Arm 也不能代表鲲鹏。

## 结果

[GitHub 52671957203](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52671957203)
使用上述旧版方法与合并版。每列先在同一次窗口内按调用数归一，差值与百分比再逐对计算中位数。

| CPU | 原版线程 µs | 合并线程 µs | 配对节省 µs | 配对降幅 | 合并更快 | 配对墙钟节省 µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Arm](evidence/aarch64/original.json) | 157.17 | 146.82 | 10.48 | 6.71% | 8/8 | 10.46 |
| [x86](evidence/x86_64/original.json) | 89.37 | 81.49 | 8.00 | 8.95% | 8/8 | 7.99 |

两端在当前代测边界的 required_recovery 都为零。真机若因新核或流依赖增加超过这部分的
净主机开销，结论可能翻转。上游 CPU PyTorch 写入和空提交的差值不代表设备节省。
与[中间方案对照](../README.md)使用不同机器和运行，不能相加。
