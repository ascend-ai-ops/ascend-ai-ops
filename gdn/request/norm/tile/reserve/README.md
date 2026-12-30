# A2 门控归一化的静态 UB 申请

## 入口与验收

沿用 [scratch](../scratch/README.md) 的 64 行预填充和 15 行解码。
输入是同一份 BF16 读出、打包的门控视图和权重，输出每行 4096 列，
继续交给原输出投影和反馈选择。只在已审核的这两份内核的 PrimFunc 上打开
`tl.gdn_norm_16x128_ub`。比较同机同一输入，要求 79 行 BF16 输出、16 次投影、
反馈选择和原有 21 项计数逐项相同。每一步调用者提供的输出地址必须保留。

把 [C++ 后端补丁](codegen.patch) 应用于 [TileLang-Ascend 固定版本](https://github.com/tile-ai/tilelang-ascend/tree/89a9364e47a341fffdd65ed94786b1d4f9b6a78c)。
先应用 [scratch 模板补丁](../scratch/common.patch) 和 [核体补丁](../scratch/kernel.patch)。
重建对应后端后在 `tilelang.lower` 前对这两份函数调用
`f = f.with_attr("tl.gdn_norm_16x128_ub", 1)`。清除对应编译缓存。
默认不加属性，回退时移除它并重新构建内核。

## 分配依据

[规划器](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/transform/ascend_memory_planning.cc#L84-L99)
按变量写入字节地址和容量。
[后端](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/target/codegen_ascend.cc#L1001-L1042)
在发出各个 [GetWithOffset](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/target/codegen_ascend.cc#L805-L850)
之前统一申请 196352 B。这里要求 A2、四个 BF16 参数、1:2 模式，禁用异常转储。
按名称和字节数核对全部 14 个连续的 UB 区间，包含 4096 B 的归约临时区。
末项 result 位于偏移 54208，2048 个 BF16 在 58304 结束。预期单任务少申请
138048 B，保持所有地址与其他四种片上缓冲区不变。额外分配、改变布局、缺失映射
或缺少标记均保留原始容量。使用方仍需审核内联源码没有隐式越界访问，
属性只授予上述已核对的版本。采用 [Tile-AI MIT 许可](../../../../LICENSE.tilelang)。

## GitHub CPU 验收路径

[工作流](../../../../../.github/workflows/gdn-reserve.yml) 复用双架构
[读出](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52484306211)
及 [scratch 固定生成物](../scratch/evidence/)。
在下载读出后的步骤运行 `python -u gdn/request/norm/tile/reserve/check.py results`。
[准备脚本](prepare.py) 固定源码 blob 并从补后源码连续取出选择函数和整个
`PreFunctionBody`，连同原常量交给 [C++ 适配器](emitter.cc) 编译。
适配器以归档 TIR 两张映射表和实际参数列表模拟 TVM 接口。
先要求未标记的生成前缀逐字复现，改动临时区大小也应回退。
开启标记后重新发出前缀，要求唯一差异为 UB 参数，其余核体逐字沿用。

[回放](check.py) 复用原有的 21 项计数和边界检查。[额外观察](observe.h)
逐任务核对实际传给 CPU TPipe 的值及其后备存储大小。预填充 128 个任务，
其后 15 次解码各 2 个。C++ 适配器没有编译完整 TVM，未覆盖属性在前端传递时
是否保留、真实 CANN 编译、硬件调度、物理占用或时延。设备上还需检查 ReduceSum
临时区约束和编译后的保留量。申请量变化本身不足以推断并发或设备加速。

## 双架构结果

[GitHub 52662770783](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52662770783)
在 [Neoverse-N2](evidence/aarch64/reserve.json) 和 [EPYC 9V74](evidence/x86_64/reserve.json)
均观察到 158 次任务申请从 196352 B 变为 58304 B，少 138048 B。
同机 79 行输出、16 步投影、反馈与 21 项计数均保持一致。
两个架构的[预填充](evidence/generated/prefill.cc)和[解码](evidence/generated/decode.cc)
源码逐字节相同。当前证明范围为真实代码生成函数加容器适配器，尚需检查实际 TVM 类型与属性传递。
