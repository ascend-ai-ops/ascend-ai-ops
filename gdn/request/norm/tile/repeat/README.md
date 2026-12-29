# 在 A2 上复用 128 项门控 RMSNorm 权重

## 入口与交接

[原始核体](../../evidence/prefill.cc#L78-L85) 在每个向量任务中将 128 项 FP32 权重复制成
16 行，下一条乘法是这份展开数据的唯一消费者。
保留[原入口](../kernel.py)的四个 BF16 参数、打包 z 的步长和调用方的输出地址。
在 GitHub 双 CPU 生成环境执行 `python gdn/request/norm/tile/repeat/emit.py results`。
[生成脚本](emit.py) 在临时目录给原入口应用 [TIR 源码补丁](kernel.patch)，
将 [C++ 片段](weight.inc) 作为 `T._src_code` 的参数送入 TileLang。
删除权重展开缓冲发生在 UB 规划之前。输出的两份 AscendC 和 TIR 直接来自编译器。
`tile.json` 中 `kernel_sha256` 仍对应上级视图构造器，另记补丁、补丁后源码、
C++ 片段及两份生成代码的摘要。

## 向量地址

保留前一条归一化乘法与当前乘法之间的 `PIPE_V`。按列分为两个互不相交的
64 项区间，分别以 0 和 64 为起点执行 FP32 乘法。连续 mask 取 64，重复 16 次。
`BinaryRepeatParams` 前三项均取 1，最小地址单位是 32 字节。
目标和首个输入的重复步长均为 16，即每行 512 字节，第二个输入的重复步长为 0。
每次都从同一段权重取值。一个任务原地更新 x32 的全部 2048 项，
权重只读，两个区间没有跨次数据依赖。保留原有归约、逐行倒数广播、门控和最终 BF16 舍入。

参数顺序见 [TileLang 的二元向量模板](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/tl_templates/ascend/common.h#L1490-L1503)，
连续 mask 重载见 [同版 Mul 调用](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/tl_templates/ascend/common.h#L701-L715)。
[Ascend 上游实现](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/csrc/attention/inplace_partial_rotary_mul/op_kernel/inplace_partial_rotary_mul.h#L176-L186)
也使用第二输入零步长复用一段 FP32 向量。这里独立实现 128 列布局。

## 适用范围与否决

仅支持已归档的 A2、TileLang 0.1.4 和 `[16,128]` 完整向量任务。
[这版 codegen](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/target/codegen_ascend.cc#L510-L519)
对普通自定义外部符号缺少通用发射路径。
[源码内联入口](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/target/codegen_ascend.cc#L2749-L2759)
逐行输出字符串，额外传入的读写地址记录在 TIR 中，但它不会替换 C++ 内的变量名。
因此必须核对 x32、w32 的类型、范围和实际符号，以及内联调用前后完整的执行顺序。
更换编译器时需重新确认掩码管理和资源作用域。

原布局使用至 82880 字节。预期上界降到 74688 字节，少一个 8192 字节的权重展开写入。
管线预留容量、GM 读写及向量屏障数均应保持不变。双架构分别重放原版和候选的
64 个预填充读出及 15 个解码步，要求每个位置的归一化、输出投影和反馈通道逐位一致，
无越界、重复写入或缺失写入。任一静态或运行条件不满足即拒绝替换。
CPU 无法证明设备编译成功、片上吞吐或时延变化。

继承[原入口的 Tile-AI MIT 许可](../../../../LICENSE.tilelang)，Copyright (c) Tile-AI.

## 已验证结果

[GitHub 52484651206](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52484651206)
读取[摘要锁定的归档输入](../../native/readouts.json)。[预填充](evidence/prefill.cc)
和[解码](evidence/decode.cc)都有两条 64 列、16 次重复的 FP32 Mul，第二输入重复步长为零。
两种形状的 UB 最高使用字节从 82880 降到 74688，少 8192 字节。
`InitBuffer` 仍预留 196352 字节。不能据此声称实际分配、占用率或延迟改善。

[Neoverse-V3](evidence/aarch64/repeat.json) 和 [Xeon 6975P-C](evidence/x86_64/repeat.json)
各自回放原版和变体，都逐位复现 323584 项归一化结果和全部投影，选出的 16 个通道不变。
158 个向量任务合计少写 1294336 字节的逻辑片上展开数据。广播从 316 次降到 158 次，
权重 GM 读取仍为 40448 字节，事件 316 次、显式屏障 2370 次均未变化。
该变换没有尝试改变[原先的 DSL 分歧](../../README.md#运行结果)。

跨任务比较时，原 EPYC 7763 与这次 Xeon 的 16 份归一化摘要均相同，8 份投影摘要不同，
各步反馈通道仍相同。两代 Arm 的投影摘要均相同。验收以本次同机配对为准。
复现先执行 [readouts 工作流](../../../../../.github/workflows/gdn-readouts.yml)，
再将成功的运行编号传给 [repeat 工作流](../../../../../.github/workflows/gdn-repeat.yml) 的
`readout_run`。原始合成数据只在 GitHub 短期保存。
