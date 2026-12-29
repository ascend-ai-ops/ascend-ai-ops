# A2 门控 RMSNorm 复用平方缓冲

## 入口与交接

在 GitHub 的两种 CPU 环境沿用 [compact](../compact/README.md) 的 wheel、归档读出与输入目录。
先运行 `python -u gdn/request/norm/tile/scratch/emit.py results`，
再运行 `python -u gdn/request/norm/tile/scratch/check.py results`。
原始[入口](../kernel.py)继续负责 BF16 X、打包 Z、权重和调用者提供的输出视图。
[内核补丁](kernel.patch)直接作用于这一份源码，通过一条具名调用把 X、倒数、权重和工作区交给
[公共模板补丁](common.patch)，替代上一版的两个内联代码片段。
预填充 64 个 token 和解码 15 步的有效输出按每个 token 4096 列交给原投影及反馈选择。

## 最小验收

每个 AIV 任务的 `square` 位于 UB 字节偏移 25344，长 2048 个 FP32。
用同一块存储依次承载平方、128 项展开倒数和 2048 项门控分母。
相比 compact 预期移除独立的 512 B 与 8192 B 缓冲，最高使用字节从 67008 降至 58304。
核对生成的 TIR 访问描述、AscendC 调用符号、UB 区间、原始读写地址、归约和向量屏障。
分别在两台 CPU 上用同一输入执行改动前后完整核体，逐位比较全部 BF16 输出、投影和反馈。
每个任务必须完成每一阶段，所有地址、次数和顺序均吻合。任一条件不满足就拒绝替换。
逻辑展开写入、GM 流量及管线预留的 196352 B 均不应变化。

## 生命周期与别名

1. 先对 X 求平方，经过向量屏障后交给
   [clear=true 的 ReduceSum](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/tl_templates/ascend/common.h#L503-L517)。
   独立的归约工作区 `tmp_ub` 保持原位。归约后的屏障以及倒数计算的依赖链均保留。
2. 模板入口等待倒数除法完成。用[原有 brcb 封装](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/tl_templates/ascend/common.h#L1482-L1488)
   写入 `square` 的前 128 项，屏障后两次按行乘法读取该前缀。
   X 只与自己的同一元素原位重合，两个 64 列窗口不交叠。倒数、权重、X 和工作区必须互不重叠。
3. 权重乘法前的屏障等待两个窗口读完倒数块。两次权重乘法都只访问 X 和权重，
   随后的门控取负可以完整覆盖工作区。后续指数、加一和除法保留原来的向量屏障。
   模板返回时 X 仍可能在写入，调用者必须在下次访问 X 前完成向量同步。

## 固定源码与验证范围

使用 TileLang-Ascend `89a9364e47a341fffdd65ed94786b1d4f9b6a78c` 的
`src/tl_templates/ascend/common.h`，Git blob 为 `bb5c485db9081462a4e31fd606558dcd78565d8a`。
[生成器](emit.py)保留 wheel 所带头文件的摘要，选择锁定内容的临时副本并应用补丁。
在导入 TileLang 前设置 [TL_TEMPLATE_PATH](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/tilelang/env.py#L177-L187)。
[AscendC 生成器](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/target/codegen_ascend.cc#L104-L111)
发出该头的包含指令，[设备编译配置](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/tilelang/jit/adapter/libgen.py#L152-L169)
将模板根目录加入包含路径。本次只生成源码。

[CPU 桥接](bridge.py)逐字核对并包含从补后头文件连续提取的 `brcb` 与新函数，
再编译未改写的真实核体。[回放头](replay.h)提供 LocalTensor、向量指令和管线的 CPU 语义。
没有编译完整的 Catlass、CANN 或其他设备头文件，也没有验证设备调度、物理占用和耗时。
模板补丁与摘取源码保留 [Tile-AI MIT 许可](../../../../LICENSE.tilelang)，Copyright (c) Tile-AI。

## 结果

[GitHub 52491418417](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52491418417)
两端的 wheel 都含固定模板 `bb5c485d`。编译真实头文件中提取的函数与
[生成的预填充](evidence/prefill.cc)和[单行解码](evidence/decode.cc)核体后，
[Arm](evidence/aarch64/scratch.json) 与 [x86](evidence/x86_64/scratch.json)
各自的两版都通过 16 次全量比较，21 项计数均不变。
每任务 UB 的最高使用字节从 67008 降至 58304。相对最初 82880 少 24576 B，
管线仍预留 196352 B。保留所有事件、屏障和 GM 读写。

跨两次运行时，Arm 的 16 个投影摘要均复现。x86 在位置 0、66、67、73、77 的投影
与上次不同，但全部归一化输出和选择的通道相同。虽然两台机器均标为 EPYC 9V74，
[此前虚拟机](../compact/evidence/x86_64/runner.txt)可见 AVX512F 和 AVX512_BF16，
[本次虚拟机](evidence/x86_64/runner.txt)均不可见。特征差异只能说明运行条件不同，
两次未同时记录投影原语，不能断言差异来自哪段指令。
