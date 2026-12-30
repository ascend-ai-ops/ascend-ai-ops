# 校验 TileLang 的真实 A2 代码生成入口

## 入口、交接和验收

[上一阶段](../README.md) 的 79 行归一化、输出投影和反馈检查已经完成，
见 [GitHub 52662770783](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52662770783)。
本阶段只补上实际 TVM 函数和编译器的交接。沿用 scratch 发行包与锁定的模板、内核补丁，
对 64 行预填充和单行解码分别调用 `tilelang.lower`。
必须在最后一次简化后的 PrimFunc 仍能读取显式开启属性，在未修改的后端生成
196352 B 的原始预留，并在新后端生成 58304 B 的预留。只有整个生成单元与上次回放的
[预填充](../evidence/generated/prefill.cc)和[解码](../evidence/generated/decode.cc)
逐字相同，才复用上次的消费者结论。模板头也须匹配。任何偏差均拒绝交接。

## 编译范围

运行 [工作流](../../../../../../.github/workflows/gdn-reserve-native.yml)。
[驱动](native.py) 使用固定版本的
[Ascend 生成器](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/target/codegen_ascend.cc)
及 [TVM 目标注册](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/target/rt_mod_ascend.cc)。
按 [CMake](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/CMakeLists.txt#L155-L161)
从上游子模块提交取头文件和内部源码包含目录。
[GetPtrStorageScope](https://github.com/tile-ai/tvm/blob/c2921fdaf795b1103d21abc962e83a209c7258d7/src/tir/transforms/ir_utils.h#L209-L213)
位于 tvm::tir，经 TVM 的 codegen_c.h 引入。
插件只编译两个 C++ 翻译单元，链接本进程载入的发行版 TVM 与 TileLang 模块。
独立命名注册入口和生成器类，避免误用已加载的旧符号。切换仅在一次性进程内有效，
不覆盖已安装的动态库。沿用 [Tile-AI MIT 许可](../../../../../LICENSE.tilelang)
及 TVM、DMLC、DLPack 各自上游声明。

不执行设备编译和硬件计时，也未重建完整 TVM。若链接或运行失败，
保留阶段记录以区分属性丢失、编译、动态链接和目标调用失败。

## 已验证的交接

[GitHub 52664169697](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52664169697)
两个架构均调用两次新注册的目标。两个生成单元与上阶段的文件逐字节相同，
[原生编译记录](evidence/index.json)保留源文件、链接库、模板和每个分配区间的摘要。
[交付目录](../delivery/README.md)说明如何应用和撤回补丁。
