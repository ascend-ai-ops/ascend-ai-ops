# Ascend 三组请求换页时的连续状态复制

## 先核对入口

[插件注册表](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/triton_kernel_overrides.py)
把 vLLM 的预拷贝符号指向[Ascend 实现](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/ops/triton/mamba/precopy.py)。
[插件加载逻辑](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/patch/worker/patch_mamba_utils.py#L9-L23)
把时间状态的分片数设为 1。原版 vLLM 的 16 片网格不代表此部署。

入口是无远程 KV 连接器的 V2 同步单请求。运行插件的 `preprocess_state` 和 vLLM 的列号决策，
用上游 `run_fused_precopy` 调用实际被选中的迁移核，再接三组对齐、FLA 卷积和 Triton 递推。
同一组固定层分别运行未改动的 Ascend 版和候选，与之前已验收的历史、输出、页内容和反馈状态比对。
请求槽 2 保留旧列，批次行 0 的旧列已清空，避免误用表格。固定版代码在 CPU 上摘取装配，
不启动插件运行时。

## 改动与最低验收

时间状态含 524288 个 FP32 元素，每个 2 MiB。原路径每轮以 1024 个 uint64 搬 8192 B，
需要 256 轮带掩码复制，另有尾部。仅在单片、块宽 1024、元素大小及长度完全匹配、页距足够、
源和目标均 32 字节对齐时，以 8192 个 uint32 一次搬 32768 B，64 轮恰好覆盖。
每个程序只搬本层的时间状态。保留不同源偏移、64 位物理页寻址、原卷积与通用尾部逻辑。
两个不同块的起点至少相隔一个页距，同页时地址完全相同。实际流量不变。
通过开关 `VLLM_ASCEND_GDN_WIDE_PRECOPY=1` 选择，缺省不启用。切换后重启并重建内核缓存。

在 GitHub Arm 与 x86 上，127 不得搬动任何页，128 必须按程序核对源和目标地址、元素宽度、
实际读写字节与逐段覆盖。只接受三个目标页和上一步结果相等、所有非目标页未动且后续消费一致。
按调用签名降到 910B2 adapter，核对宽向量复制仍然存在。解释器循环次数无法预测实际 DMA 数、
UB 占用或带宽，保留设备测量门槛。
