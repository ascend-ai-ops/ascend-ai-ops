# A2 门控 RMSNorm 纯向量调度

## 入口与验收

在 [GitHub 双架构 CPU 工作流](../../../../../../.github/workflows/gdn-ub-vector.yml)执行
`python -u gdn/request/norm/tile/reserve/vector/run.py results`。
沿用 [reserve](../README.md) 的 58304 B、14 块 UB 和原始 FP32 除法，单独改变任务调度。
接入[真实 TVM 目标](../native/README.md)，两份生成核体分别交给原有 64 行预填充
和 15 次单行解码的投影及反馈消费者。

- 编译完整后端，关闭新属性时必须逐字节复现[两份基线](../evidence/generated/)。
  显式开启时仅准入这两份固定核。相同形状和布局、不同计算的函数也须退回混合调度。
- 直接从四个生成单元读取启动维度和任务类型。旧核的启动维度是 64 和 1，
  每组两个 AIV。纯向量核是 128 和 2，每组一个 AIV，子块编号恒为 0。
  回放按读出的维度遍历任务，检查每个实际读写地址、打包 Z 空洞、上下界和完整覆盖。
- 同机逐位比较 79 行 BF16 输出、16 次投影和反馈，以及原有 21 项计数。
  预期 158 个有效 AIV 工作项，UB、GM、门控计算和同步顺序均须保持不变。

## 任务映射

原 [TIR 构造](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/ir.cc#L280-L318)
产生 `cid` 和长度为 2 的 `vid`。显式设置 `threads=1` 会选择混合 1∶1，
仍保留 Cube。A2 的[逻辑块索引](https://github.com/hicann/asc-devkit/blob/82afd9f25351864e3f5c7a62942b042c6d379b5c/impl/basic_api/dav_c220/kernel_operator_sys_var_impl.h#L56-L85)
在 1∶2 混合模式下为 `2 * group + sub`。改成
[纯向量入口](https://github.com/hicann/asc-devkit/blob/82afd9f25351864e3f5c7a62942b042c6d379b5c/examples/01_simd_cpp_api/00_introduction/01_add/add_tpipe_tque/add_tpipe_tque.asc#L20-L38)
后[每组只有一个子块](https://github.com/hicann/asc-devkit/blob/82afd9f25351864e3f5c7a62942b042c6d379b5c/docs/zh/api/SIMD-API/basic_api/tool_interface/system_resources_and_variables/GetSubBlockNum_ISASI.md#L52-L72)。
因此把主机 `numBlocks` 加倍，设 `p = GetBlockIdx()`，令 `cid = p / 2`，
`vid = p % 2`。每个 p 仍覆盖原来的 16 个头，每头 128 列。
预填充 Z 保持 `12288 * cid + 2048 * vid`，X 和输出均为
`4096 * cid + 2048 * vid`。单行解码的三个偏移均为 `2048 * vid`。

## 启用和回退

1. 以 [reserve 的固定源码和补丁顺序](../README.md) 为基础。不要叠加
   [零步长除法](../broadcast/README.md)。在 TileLang-Ascend 源码根执行
   `git apply --unidiff-zero /path/to/vector/vector.patch`，再执行
   `python /path/to/vector/units.py .`。保留本仓库相对目录，使
   [生成脚本](units.py)能读取旧版归档和许可证。重建后端及对应内核，清理编译缓存。
2. 调用 `tilelang.lower` 前，在 `tl.gdn_norm_16x128_ub=1` 基础上调用
   `fn = fn.with_attr("tl.gdn_norm_16x128_vector", 1)`。
   [后端补丁](vector.patch)仅对 A2 单函数模块检查四个 BF16 参数、形状和连续布局，
   原始混合单元必须与锁定源码逐字节相同。命中时用独立生成器从原 PrimFunc
   再次发射代码，编译期多做一次源码生成。未命中时直接返回原单元。
   如需回退，移除新增属性并清理编译缓存，继续使用原混合入口。
3. [验证驱动](run.py)用临时插件编译两个完整后端翻译单元，检查真实目标收到的
   PrimFunc 属性、UB 地址表和生成单元。另以相同布局、不同 epsilon 的单行函数
   核对拒绝条件。仅给临时副本应用 [CPU 头文件补丁](replay.patch)。
   两个版本的 AIV 核体都按原样编译，启动语句在主机侧读取。每次回放均检查
   GM 读写、UB 区间和调用者输出视图，投影与反馈沿用原消费者。

## 证据边界

按源码指定的配比推导，原调度还包含 79 个没有业务计算的 AIC 工作项。
纯向量入口可以表达不启动这些 AIC 的意图。主机启动次数仍是 16。
CPU 不执行 Cube、CANN 设备编译或硬件调度。须在目标设备核对编译后内核类型、
实际启动的资源、汇编与时延，才能确认物理任务减少及性能变化。
继续保留 L0、L1、UB 初始化和 `pipe.Destroy()`。
[初始化](https://github.com/hicann/asc-devkit/blob/82afd9f25351864e3f5c7a62942b042c6d379b5c/impl/basic_api/kernel_tpipe_impl.h#L362-L426)
登记各存储池中的缓冲描述，[释放过程](https://github.com/hicann/asc-devkit/blob/82afd9f25351864e3f5c7a62942b042c6d379b5c/impl/basic_api/kernel_tpipe_impl.h#L577-L625)
涉及事件和流水屏障。CPU 模型未验证这些设备副作用，尤其要核实目标 SDK 对
纯向量入口中这段公共初始化及其后缓冲访问的支持。
保留 [Tile-AI 的 MIT 声明](../../../../../LICENSE.tilelang)，Copyright (c) Tile-AI。

## 双架构回执

[GitHub 52669454550](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52669454550)
已验证 [Arm](evidence/aarch64/vector.json) 和 [x86](evidence/x86_64/vector.json)。
实际生成的[预填充](evidence/generated/prefill.cc)和[解码](evidence/generated/decode.cc)
在两个架构分别逐字节一致。回放 158 个 AIV 工作项，16 次主机启动，保留 58304 B 申请。
源码规定的配比不再需要 79 个空 AIC 工作项。硬件执行情况待核实。
