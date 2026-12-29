# 在门控 RMSNorm 的适配器 IR 中折叠两次广播

## 入口与交接

仅对归档的 Ascend910B2 [解码](../evidence/candidate1.mlir)和
[预填充](../evidence/candidate64.mlir)做独立 C++ 实验。
输入来自[上一步](../README.md)的 `_layer_norm_fwd_1pass_kernel_npu`。
每个程序有 32 或 64 行，宽 128。权重长度为 128，归一化倒数每行一个。
原 IR 先把倒数广播到整行，乘 X，再把权重广播到所有行，乘前一结果。
[变换](GdnBroadcast.h)将连续的四个操作换成一个 `linalg.generic`。
两个并行维度为 i、j，依次读取 X(i,j)、inv(i)、W(j)，写入原空张量的 (i,j)。
标量区按 `(X * inv) * W` 先后做两次 FP32 乘法，不允许重排或新增快速数学标志。
平方和归约、预填充的动态有效范围、Z 的跨 token 寻址、SiLU 和最终 BF16 写回均保留。
业务输出沿用原调用者的 `core_attn_out`，按 token 展平为 4096 列后交给输出投影。

将本目录头文件放在临时包含目录的 `ascend/include/TritonToLinalg/` 下，
以 C++17、MLIR 19 构建[独立驱动](driver.cc)。入口沿用[单步写回实验](../../single/coalesce/README.md)的约定。

```sh
./driver ../evidence/candidate1.mlir Ascend910B2 merge
./driver ../evidence/candidate64.mlir Ascend910B2 merge
./driver ../evidence/candidate1.mlir off keep
./driver ../evidence/candidate64.mlir Ascend910B1 keep
```

## 最小验收

驱动在变换前后验证整个模块，第二次应用必须保持不变。关闭、目标不符、形状或广播轴不符、
链上结果有额外消费者、乘法带快速数学标志或待删除操作有额外属性时，保持原 IR。
命中时两个显式广播消失，只生成一个带两个标量乘法的并行循环域。
每程序少表示 32 KiB 或 64 KiB 的 FP32 广播结果，另一个矩阵乘法中间结果也变成标量。
这些数字只描述 IR 的逻辑张量大小。编译器可能复用或重新物化缓冲区，实际 UB、GM 和设备耗时待测。
两种 GitHub CPU 均需继续把两版 IR 降到本机执行，核对相同输入上的有效 BF16 输出、
边界哨兵和随后的投影及反馈。任一不符就否决。

## 设备编译阻塞

当前只提供独立原型。公开 AscendNPU-IR 提交 `bc1d74290bd4d216f10957cf4ba730558c851ab8` 的
[HFusion 预处理顺序](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Dialect/HFusion/Pipelines/HFusionPipelines.cpp#L80-L115)
先做 LinalgToHFusion，随后才运行 ConvertGenericToNamedOp 和 GenericUnroller。
[前者的转换目标](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Conversion/LinalgToHFusion/LinalgToHFusion.cpp#L654-L701)
明确将 `linalg.generic` 标为非法。membase 路径的两条 generic 规则分别要求
[没有输入的 arange](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Conversion/LinalgToHFusion/LinalgToHFusion.cpp#L261-L275)
或 [GenericAtomicRMW 属性](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Conversion/LinalgToHFusion/LinalgToHFusion.cpp#L425-L444)。
本例有三个输入，且无原子写。该 IR 若原样到达这一阶段，转换会失败。
需要先证明目标安装版本存在可用的更早转换或在该处添加合法化路径，再评估设备接入。
此处不修改生产后端，不据此推断其他 CANN 版本的行为。

新增 C++ 文件采用 [MIT 许可](../../../LICENSE.triton)，归档 IR 的来源与上游许可见[原实验](../README.md)。

## 实验结论

[GitHub 52487046551](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52487046551)
用 MLIR 19 构建了独立 C++ 驱动，实际改写[解码](evidence/ir/fold1.mlir)和
[预填充](evidence/ir/fold64.mlir)。关闭时和 910B1 目标保持不变，改写后通过模块验证与幂等检查。
[Arm](evidence/aarch64/fold.json) 与 [x86](evidence/x86_64/fold.json)
分别执行变换前后的本机代码。全部 79 个读出归一化和下游投影逐位相同，
16 份归一化摘要也分别复现同架构上一步 TileLang 回放。
CPU 降至循环时，解码的静态 scf.for 从 43 个降至 37 个，预填充从 50 个降至 44 个，
栈分配站点仍为 14 和 15。没有据此测算设备内存或加速。
[空白还原清单](evidence/source-format.json)保留 MLIR 打印器行尾信息。
因上述 HFusion 合法性限制，这一原型不进入设备候选，未给生产后端添加开关。

## 原有下游能否避免整幅广播

同一公开版本已经有两次独立的带步长向量乘法路径。
[HFusion 的广播内联](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Dialect/HFusion/Transforms/InlineBrc.cpp#L117-L135)
要求输入像标量，不能据此认为它会消除本例两个向量的广播。关键在更后的 HIVM。
张量 [`arith.mulf`](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Conversion/ArithToHFusion/ArithToHFusion.cpp#L490-L500)
经逐元素二元算子变为 [`hivm.hir.vmul`](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Conversion/HFusionToHIVM/HFusionToHIVM.cpp#L206-L216)，
[`linalg.broadcast`](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Conversion/HFusionToHIVM/HFusionToHIVM.cpp#L600-L635) 补回长度为 1 的维度后变为 `hivm.hir.vbrc`。
当 [HIVM 张量编译开启](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Dialect/HIVM/Pipelines/HIVMPipelines.cpp#L525-L539)时，
[缓冲化前的内联](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Dialect/HIVM/Pipelines/HIVMPipelines.cpp#L259-L263)
可把[纯张量、单轴、非 i64 和 i1 的广播](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Dialect/HIVM/Transforms/InlineOTFBroadcast.cpp#L107-L150)
改为直接向消费者传入原数据和广播轴。
[末轴白名单](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Dialect/HIVM/Transforms/InlineOTFBroadcast.cpp#L46-L74)包含 VMul，非末轴也满足
[VMul 的二元运算和 BroadcastableOTF 条件](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/include/bishengir/Dialect/HIVM/IR/HIVMVectorOps.td#L697-L719)。

假设仍为二维 FP32、行数 R 为 32 或 64、矩阵行步长 128、末维连续且块对齐，
按[每块 32 B、每次重复 256 B](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Template/include/Vector/VecUtils.h#L24-L31)和[二维模板的循环选择](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Template/lib/Vector/Elementwise/EltWise2D.cpp#L411-L493)，
每次乘法可分成两段各 64 列，段内按行重复 R 次。以下步长均以块为单位，广播量位于右操作数。

| 右操作数 | 预期 HIVM | 右操作数块步长、重复步长 | 广播临时空间 |
| --- | --- | --- | --- |
| 归约倒数 `[R,1]` | `vmul broadcast = [1]` | 0、1 | 每行 8 个 FP32，共 1 或 2 KiB |
| 权重 `[1,128]` | `vmul broadcast = [0]` | 1、0 | 0 |

倒数连续时，[末轴准备逻辑](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Template/lib/Vector/Elementwise/EltWise2D.cpp#L537-L610)用 VBRCB 扩为每行一块，行步长不为 1 时可能逐行取标量并同步。
[临时区大小](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Template/lib/Vector/Elementwise/EltWise2D.cpp#L721-L751)按 8 行向上取整。权重对应[已有的右输入内联测试](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/test/Dialect/HIVM/hivm-inline-otf-broadcast.mlir#L17-L25)。
最终模板把块和重复步长传给 [vmul 指令](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Template/include/Vector/VecUtils.h#L760-L771)。
两次乘法之间的 FP32 中间张量能否复用仍需单独核对。

现有 Triton-Ascend wheel 只归档到适配器 IR，无法证明所配设备编译器的版本、
开关、切块与布局命中以上条件。未来先检查未改基线在内联后的两个 VMul、实际步长和 UB 分配。
若已使用这些路径，否决重复消除广播的改动。若仍物化整幅广播，先定位未匹配的阶段与布局条件。
