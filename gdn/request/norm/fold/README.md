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
