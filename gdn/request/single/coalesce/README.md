# 在 Ascend 的 MLIR 写回阶段合并单行解码字段

## 入口和选择

[上一步](../README.md)降低了主机提交数，但在 [实际 910B2 适配器结果](../evidence/single.mlir)
中，单元素写回出现 17 次。序列长度和填充、查询起点与累计 logits 实际分别是长度 4、6、2 的
连续 int32 数组。编译器可以把每组首项和相同的尾项合成一份张量，按既有接口一次写回。
每组从零偏移开始，既不假设后端支持标量 GM 写，也不把写入向外取整到 32 字节。

编译器改动只处理 910B2 上已确认的单程序入口 `_prepare_single_decode`，
由显式编译选项控制。在转换为 Linalg 后检查三个参数的写入范围、静态步长、首项与尾项来源。
一组内只允许连续排列、交替出现的视图和写回，不跨任何其他操作，不跨分支，不改变读写次序。
需三个组同时匹配，任一个发生变化就完整回退。编译选项必须能区分布尔真和字符串。
保留计算设备位置、采样 token 的条件分支和 i8 掩码的原始操作。

## 最小验收

使用 GitHub 两台异构 CPU，在锁定文件上应用补丁，编译补丁中的 C++，将上一步归档的原始
MLIR 交给这段变换。MLIR 必须通过验证，写回位置由 17 降为 8，单行布局的元素总数仍为 17。
关闭、其他架构或中断连续写链的输入不得变化。把变换前后的 IR 都继续编译为本机代码，
按先前的 15 组反馈重放，验证输出、提示保护和哨兵。该实验衡量等价性与 IR 变化。
实际小块搬运是否更快、CANN 是否已合并以及能否直接生成设备二进制尚未知。

## 为什么选择这个位置

[上游 StoreCoalescingRule](https://github.com/triton-lang/triton-ascend/blob/89e4bfea95e050244baa9240811e497c7df1461b/third_party/ascend/lib/TritonToGraph/Rules/StoreCoalescingRule.cpp#L189-L226)
匹配已有张量。单指针标量写到[后面的 LoadStoreConverter](https://github.com/triton-lang/triton-ascend/blob/89e4bfea95e050244baa9240811e497c7df1461b/third_party/ascend/lib/TritonToLinalg/LoadStoreConverter.cpp#L1151-L1177)
才变成单元素张量。原先的交织优化也不覆盖这里的连续写。
[公开下游 A2/A3 处理](https://github.com/Ascend/AscendNPU-IR/blob/bc1d74290bd4d216f10957cf4ba730558c851ab8/bishengir/lib/Dialect/HIVM/IR/BiShengIRAggregatedOpInterface/DecomposeOperation.cpp#L1456-L1503)
对标量 GM 写的缓存可见性、UB 源地址对齐有单独约束。该公开版本不能代表实际 CANN 安装包。
因此保留既有的 `materialize_in_destination`，让后端继续负责搬运选择和同步。
一次正常解码仍写 73 字节，写入位置数与物理 DMA 指令数需分开核查。

将 [SingleDecodeStores.h](SingleDecodeStores.h) 放入 Triton-Ascend 的
`third_party/ascend/include/TritonToLinalg/`，在锁定版本应用 [backend.patch](backend.patch)。
这一组独立于冷分支补丁。编译器重新构建后只在目标内核启动时传
`enable_single_decode_stores=True`。原版及其他内核不传该选项。
[验证脚本](verify.py)检查补丁应用和开关类型，用相同头文件构建独立 C++ 驱动。
未构建完整 Triton Python 扩展和设备编译器。

## 结果

[GitHub 52479673131](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52479673131)
在 [Neoverse-V3](evidence/aarch64/coalesce.json) 与 [Xeon 6975P-C](evidence/x86_64/coalesce.json)
通过。实际 C++ 变换产生[相同的适配器 IR](evidence/ir/coalesced.mlir)。
按顺序的写回宽度从十七个 1 变为 `[1,4,1,6,2,1,1,1]`，采样判断分支与四处读取仍在。
关闭、改为 910B1 或在最后一组插入读取时整份 IR 均保持原样。

[原生验证](native.md)在两端对变换前后各执行 16 次。每一步都验证 14 个参数两端各
64 字节的哨兵。15 步输入字段与先前解释器归档的完整摘要逐一吻合。
在位置 63、提示长 64 的分支校验中，两版都保留已有 token 123456。
这一步已验证 CPU 编译后的行为，不包含 A2 上的指令选择、缓存可见性或性能。

为符合仓库行尾约定，[归档文件](evidence/ir/coalesced.mlir)去除一个结尾空行。
[格式清单](evidence/source-format.json)保存恢复内容和原始摘要。
