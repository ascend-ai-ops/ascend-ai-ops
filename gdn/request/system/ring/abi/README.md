# FLA 单行卷积的稳定 ABI 与共享页

入口是固定版本的 [V2 解码](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L986-L1001)。
已有调用方提供输出张量。固定 FLA 56d1c7cb 的 C++ [launch](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/torch_custom/fla_npu/csrc/src/stable_causal_conv1d_common.cpp#L82-L120)
在验证输出和创建输出描述符时重复扫描同一个张量，分两次收集尺寸、步长、偏移、底层空间、类型与设备。
两次之间没有修改张量布局。复用本次调用的元数据，保留缺省分配、错误分支、实际输出对象和队列所有权。
只对稳定 ABI 入口有效。图重放若没有再次进入该入口，不能把构图时的减少当成逐 token 节省。

## 交接与验收

1. 复用[共享页实验](../rows/tile/hybrid/README.md)的四槽和预填充 64 行、反馈 15 次。
   在底层分配前后增加保护字节，保留非零 storage_offset。单次调用使用真实 PyTorch CPU 张量，
   通过 AOTI 新句柄交给 FLA 原版及修改后的 C++ UPDATE 入口。使用 FLA 自带的 PyTorch 2.9 稳定 ABI 头。
2. [元数据提取](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/torch_custom/fla_npu/csrc/include/stable/acl_meta.h#L149-L195)
   计算存储首地址，ACL 描述符单独保存偏移和步长。
   [算子注册](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_host/causal_conv1d_def.cpp#L23-L42)
   将 convStates 和 X 设为 IgnoreContiguous。权重在加载后已经转好布局。
   用本地 C++ 替身接收 ACL 构造参数，延迟到稳定 ABI 函数返回后才消费描述符。
   直接以描述符还原的地址和步长调用既有 UPDATE CPU 模型。检查偏移恰好处理一次。
3. 同机原版和候选必须逐步交付一致的历史、递推、投影、选中通道和下一步反馈。
   未选中槽、同页递推区、页尾以及外部保护区在卷积时保持原值。每次提交必须有六个活的张量描述符，
   队列消费后全部释放。通过链接器统计 AOTI 实际调用，只有输出的元数据采集从两次降为一次才保留。

本实验不运行 CANN。真实的 [GetOptionalInputStride](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_host/causal_conv1d_tiling_validation.h#L434-L450)
缺少三维步长会回退为紧凑布局。需在同一次设备调用比对 `FLA_STABLE_DEBUG_DESC=1` 与 tiling 记录，
核实原地回写。CPU 的延迟调用仅检查所有权，不模拟异步线程竞争。保留 FLA 原始许可和 NOTICE，
PyTorch 头文件仅在 GitHub 临时构建目录原样使用并保留其 LICENSE。

## 双架构结果

[GitHub 52662290208](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52662290208)
由 [Neoverse-N2](evidence/aarch64/abi.json) 和 [EPYC 9V45](evidence/x86_64/abi.json)
运行。两端同机比较每步请求一致，跨架构选择的 16 个反馈通道也相同。
两版每步各创建六份描述符，在稳定 ABI 入口返回后消费一次队列，随后销毁全部六份。
观测到 convStates 的底层长度 4292800、首偏移 32、页距 1073184，单位为 BF16 元素。
每步 aoti_torch_get_dim 从 7 次降为 6 次，减少的调用全部来自已提供的输出，共少 15 次。
没有实测设备耗时。本次在上一步原始和混合页内核两端分别接入原版和候选适配层。
选择的页号和边界仍来自测试输入，后续工作要接入实际生成它们的元数据构建器。

[独立补丁](reuse.patch)应用于 FLA 源码根目录，和设备端的四个选项互相独立。
必须重建稳定 ABI 动态库才能生效，若要撤回就换回原始动态库。
