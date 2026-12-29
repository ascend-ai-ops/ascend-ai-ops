# 单请求写回合并的主机原生验收

## 入口与交接

在 GitHub 托管的 Ubuntu 24.04 AArch64 和 x86-64 上调用
[`native.check(tmp, original, optimized)`](native.py)。`tmp` 是每次验收独占的空目录。
输入为 [910B2 适配器原始模块](../evidence/single.mlir) 和 C++ 变换产生的模块。
两者均应保留 `_prepare_single_decode` 的签名与动态分支。
使用 LLVM 19、MLIR 19、Clang 19 和 Python 标准库，分别生成两个本机共享库。

转入主机工具链时只移除设备目标及入口签名上的设备元数据。转换前后保留完整函数体，
由 MLIR 负责[写回缓冲化](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/mlir/lib/Dialect/Bufferization/IR/BufferizationOps.cpp#L581-L601)、
循环、条件分支和 LLVM 转换，生成接收一维 memref 描述符指针的
[C 包装入口](https://github.com/llvm/llvm-project/blob/llvmorg-19.1.7/mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp#L118-L165)。
经 `mlir-translate-19` 和 `clang-19` 生成本机指令。
Python 通过 ctypes 直接调用两个入口，禁止用手写循环替换 MLIR 中的计算。
中间文件留在临时目录，报告保存转换参数和源码、LLVM IR、本机库的摘要。
任一模块解析、转换、链接或核对失败即拒绝候选。

## 验收

沿用 [上次运行](../evidence/index.json) 的本机架构 `single.json` 和
[原始缓冲摘要顺序](../run.py)。先核对归档的两条输入路径一致，且 12 个业务张量的
类型、形状符合实际签名。每版分别跑以下两组。

- 将请求行固定为 2。使用上一步反馈的通道及当前步记录的位置 64 至 78，共 15 次。
  每次独立初始化输入和输出，逐元素检查 4 项序列长度、6 项查询边界、
  2 项累计 logits、局部位置、logits 索引和完整的 512 项输入、位置及字节布尔掩码。
  九个缓冲按原顺序拼接后必须复现对应步骤的 `fields` SHA256。
- 额外令已处理位置为 63、提示长度为 64。此时序列长度恰好等于提示长度，
  原有的提示 token 必须保留，其他缓冲仍应完整更新。这个分支样本单列，
  不计入归档解码步骤。

每次调用都核对 14 个 memref 的前后哨兵、只读输入、同步锁、工作区和未使用的尾部。
所有可写位置预填非预期值，防止遗漏写入被初始值掩盖。对照版与候选版须分别满足参考值，
并产生一致的逐步摘要。检查覆盖指定样本的可观察写入，无法排除所有无效读取。

这里重放已归档的通道，后续注意力和采样没有重新执行。MLIR 写回站点的变化可由编译器
记录，主机结果只证明这些输入下的语义，不能据此判断设备上的写入次数、带宽或耗时。
源内核遵循 [vLLM Apache-2.0 许可](../../../LICENSE.vllm)，沿用
[单行内核](../single_decode.py) 中的权利声明。
