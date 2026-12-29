# AArch64 BF16 权重在两种分块布局之间的转换

## 入口和验收

从 [vLLM 82b18633 的 prepack_weight](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/csrc/cpu/dnnl_helper.cpp#L123-L135)
进入。在固定 vLLM 根目录应用 [blocked.patch](blocked.patch)，将
[ArmBlockedReorder.h](ArmBlockedReorder.h) 放到 `csrc/cpu/` 或把头文件所在目录加入
处理器的 include 路径。沿用[原 Arm 构建](../README.md)的 OpenMP、
`VLLM_USE_ACL`、oneDNN 头文件和编译选项，候选仅增加
`-DVLLM_ARM_BF16_BLOCKED_REORDER=1`。默认关闭，不叠加初始探测形状补丁。

原版和候选按[业务交接](handoff.md)从 64 行进入单行，再回到 64 行。
首次从 `ba` 打包仍由 oneDNN 完成。切换时直接读旧打包区，写入原处理器已分配的
`packed_weight`，成功后沿用原有的持有和替换顺序。没有额外权重数组、跨次缓存或
权重副本。原有切换期间仍会短暂共存新旧两份内存。

1. 对照 [原调用记录](../probe/evidence/aarch64/original.txt)，候选应保留两次构造重排，
   消除两次切换中总共四条 oneDNN 重排日志。每次乘法的实现、布局与维度须保持一致。
2. 两个方向、两组矩阵均需对完整物理字节做摘要，分别比对原版及按逻辑坐标生成的
   独立布局参考，并核对每一步的 GateUp、激活和 Down。单凭重排日志消失不足以确认正确。
3. 仅在全部满足后比较两次换形和整轮的单线程耗时。双向仍需写入
   `2 × (90 + 45) MiB` 的权重，不能将被替换的 primitive 计为节省的传输量。
   本实验只针对命中这两种布局的 CPU 处理器，不能推断鲲鹏、NPU 或服务性能。

## 地址推导

逻辑权重为 `[K,N]`，用 `k,n` 表示坐标。按 oneDNN 9c5be1cc 的
[布局定义](https://github.com/uxlfoundation/oneDNN/blob/9c5be1cc59e368aebf0909e6cf20f981ea61462a/src/common/memory_desc_wrapper.cpp#L199-L213)、
[外层步长](https://github.com/uxlfoundation/oneDNN/blob/9c5be1cc59e368aebf0909e6cf20f981ea61462a/src/common/memory_desc_wrapper.cpp#L42-L80)
及 [off_v](https://github.com/uxlfoundation/oneDNN/blob/9c5be1cc59e368aebf0909e6cf20f981ea61462a/src/common/memory_desc_wrapper.hpp#L572-L609)，
两种物理偏移以 BF16 元素计，除法均为整数除法。

```text
BA4b4a       (n/4) * (4*K) + (k/4) * 16 + (n%4) * 4 + k%4
BA16a32b2a   (n/32) * (32*K) + (k/32) * 1024 + ((k%32)/2) * 64 + (n%32) * 2 + k%2
```

每个 32×32 块含 8×8 个 4×4 小块。在一个小块内，`BA4b4a` 为每个 n 连放
四个 k。两次 128 位加载把相邻的两个 BF16 当作一个 32 位单元。
`vuzp1q_u32` 和 `vuzp2q_u32` 分别提取四个 n 的前后两对 k，写到相距
64 个 BF16 的位置。反向使用 `vzip1q_u32` 和 `vzip2q_u32` 还原。
只重排原始位，保留有符号零、NaN 载荷等全部位模式。

## 限定

只处理单线程 OpenMP、AArch64 NEON、原始连续 `[N,K]` 的 BF16 投影，
`(K,N)` 为 `(2560,18432)` 或 `(9216,2560)`。
按[固定版本内部字段](https://github.com/uxlfoundation/oneDNN/blob/9c5be1cc59e368aebf0909e6cf20f981ea61462a/src/common/memory_desc.hpp#L301-L361)
同时校验两端秩、数据类型、尺寸、原点、填充、外层步长、内块顺序、额外标志和
[所需字节数](https://github.com/uxlfoundation/oneDNN/blob/9c5be1cc59e368aebf0909e6cf20f981ea61462a/include/oneapi/dnnl/dnnl.hpp#L3362-L3369)。
地址重叠或任一条件不满足，均在首次写入前退回原 oneDNN 路径。
升级 oneDNN 需重新核对内部字段。仍遵循原处理器的串行调用约束。
