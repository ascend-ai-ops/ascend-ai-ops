# 仅在 GDN 冷启动分支构造零张量

## 入口、交接和验收

沿用 [52468354794 的双架构归档](../evidence/index.json)。[FP32](../evidence/ir/candidate-fp32-gather.mlir)
和 [FP32 转 BF16](../evidence/ir/candidate-cast-gather.mlir) 的 910B2 适配器输出都在读初态标志前
构造了 8192 个零值，只有 `scf.if` 的 else 使用它们。每个热程序可能额外构造 32 KiB 或
16 KiB 临时数据。CANN 后续可能已经消除这项工作，实际 UB 占用和延迟尚待设备验证。

入口为 `python gdn/state/sink/verify.py results`。在 GitHub CPU 上安装版本一致的
`llvm-19-dev libmlir-19-dev mlir-19-tools`、C++17 编译器、Git、curl 和 Python 3.11 以上。
`MLIR_PREFIX` 默认取 `/usr/lib/llvm-19`。脚本按两份 lower.json 核对输入摘要，从固定
Triton-Ascend 源码应用[补丁](cold-fill.patch)，把补丁中的 C++ 代码编译到独立驱动，
再将四个 gather 经过真实 MLIR 解析、校验和优化，输出 `results/sink.json` 和各版 IR。

- 默认关闭，非目标架构和原版的掩码读取都保留原 IR。
- 两个候选开启后，`tensor.empty`、`linalg.fill` 在 else 内，零值只写入冷行。
  热行继续读物理索引，做 64 位页偏移乘法和连续复制，BF16 路径保留转换。
- 候选的输出须与独立运行 `mlir-opt` 标准 `control-flow-sink` 的结果一致。
  除允许下沉的零标量、空张量和填充操作外，原有数据依赖和控制流均须保持。

## 编译接点和边界

[DenseConstantConverter](https://github.com/triton-lang/triton-ascend/blob/89e4bfea95e050244baa9240811e497c7df1461b/third_party/ascend/lib/TritonToLinalg/TritonOpConverter.cpp#L1098-L1113)
将已提升的张量常量原地展开为 `tensor.empty` 和 `linalg.fill`。
[原版掩码读取](https://github.com/triton-lang/triton-ascend/blob/89e4bfea95e050244baa9240811e497c7df1461b/third_party/ascend/lib/TritonToLinalg/LoadStoreConverter.cpp#L324-L354)
在条件内填充 memref，具有写副作用。补丁在
[ttadapter 的 pass 管线结束后](https://github.com/triton-lang/triton-ascend/blob/89e4bfea95e050244baa9240811e497c7df1461b/third_party/ascend/backend/compiler.py#L665-L672)
检查显式编译选项 `enable_gdn_cold_fill_sink=True`。它作为 NPUOptions 字段进入
[编译缓存键](https://github.com/triton-lang/triton-ascend/blob/89e4bfea95e050244baa9240811e497c7df1461b/third_party/ascend/backend/compiler.py#L1793-L1796)。
部署时需重新构建后端，并只给候选 gather 的 JIT 调用传该选项。此目录不改变 vLLM 的默认调用。

只对 Ascend910B2 上命名匹配的 gather 函数运行该 pass。其入口块必须具有单个条件分支，
目标必须是由空张量生成的 8192 元素 FP32 或 BF16 零填充，且唯一使用点在 else 的写回。
[MLIR 的下沉规则](https://github.com/llvm/llvm-project/blob/f6ded0be897e2878612dd903f7e8bb85448269e5/mlir/lib/Transforms/ControlFlowSink.cpp#L37-L52)
只移动无内存副作用且使用点被该区域支配的操作，区域最多执行一次。该 pass 可以同时移动
同一函数内其他满足条件的计算，因此仅在已知模式上启用，回归时还要比较完整 IR。

CPU 驱动使用系统 MLIR，保留无法识别的 Ascend 专属属性，不解释其设备语义。
它没有构建完整的 Triton Python 扩展、BiShengIR 或 npubin。这里验收已归档的张量 IR 和
补丁中实际使用的 C++ 逻辑，不能由此断言 NPU 有性能增益。

## 执行证据

[52470483361](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52470483361)
在 [Arm](evidence/aarch64/sink.json) 和 [x86](evidence/x86_64/sink.json) 使用 Ubuntu MLIR 19.1.1。
两个候选均通过 MLIR 验证，输出与标准 pass 相同。还原被移动的常量、空张量和填充后与输入 IR 一致。
原版、关闭开关以及其他目标均未变动。两端同名 IR 摘要相同。
[FP32 结果](evidence/ir/candidate-fp32-gather.mlir)和 [BF16 结果](evidence/ir/candidate-cast-gather.mlir)
的填零均只在冷行分支。该证据限定于 C++ 变换及适配器输出，不能证明上机收益。

使用新选项时仅允许 Python 布尔值。旧选项哈希使用字符串表示，不能让字符串
`"True"` 与布尔 `True` 复用同一个键却选择不同分支。关闭时省略启动参数。
升级编译器二进制和选项结构后，旧磁盘缓存会首次失效，计时前应独立完成预热。

[布尔守卫复测](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52473108807)
将两种布尔值和四个错误类型交给补丁的初始化检查。两端通过，生成的四份 IR 均与之前相同。
记录见 [Arm](strict/aarch64/sink.json)、[x86](strict/x86_64/sink.json)。
