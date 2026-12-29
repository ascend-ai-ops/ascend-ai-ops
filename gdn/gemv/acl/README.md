# 一次检验 ACL 的分块舍入预测

入口为 `python gdn/gemv/acl/check.py results`。固定一条 2560 维输入和 18432 行 ND 权重，保持 PyTorch 的默认 CPU 分派。对照只用从源码推出的 **4 个连续 640 列分块**，不按输出拟合块长。三路各产生 18432 个 BF16 投影值，再用[相同的 SwiGLU 和下游权重](../fixture.py)得到 9216 个激活和 2560 个输出。只记录结果，不计时。

## 预先确定的判据

* `rejected` 表示默认投影、激活、下游输出三处中，任何一处有一个 BF16 位模式不符合四段预测。保留反例及首次偏差位置。改变块长或切换 oneDNN 都属于另一项实验。
* `inconclusive` 表示三处都符合预测，但本次默认投影也与只在末尾舍入一次的 FP32 参考完全相同，无法区分两种解释。
* `matched` 表示三处逐位符合预测，且默认投影与 FP32 参考不同。该结果仅说明这一份输入上的数值规律。库版本和实际执行路径需另看 `acl` 字段与本轮默认投影区间的 oneDNN 日志。

先核对纯 FP32 投影与整数点积完全相等。整数输入分别按 64 和 512 缩放，全部部分和的分子绝对值至多为 `2560 × 31 × 15 = 1190400`，分母为 32768，均可由 FP32 精确表示。四段预测从零出发，每段将精确部分和与上次 BF16 展宽后的值相加，再按最近偶数舍入到 BF16。纯 FP32 对照到投影末尾才舍入。两条参考都显式按位舍入。最终结果写入 `results/acl.json`，保留各阶段摘要和两两比较。数值否决也正常写出报告。输入、形状或整数核对异常则中止。

## 预测的来源

1. [已有 Arm 分派日志](../evidence/dispatch/aarch64/dispatch.txt)记录了 oneDNN 3.7.1 的 `gemm:acl`，输入、重排权重和目标都是 BF16。[oneDNN 的实现](https://github.com/uxlfoundation/oneDNN/blob/8d263e693366ef8db40acc569cc7d8edf644556d/src/cpu/aarch64/matmul/acl_matmul.cpp#L284-L323)将目的张量交给 ACL。已有[整数参考与单项开关结果](../evidence/dispatch/aarch64/diagnose.json)用于定位差异。
2. PyTorch v2.10.0 的 [AArch64 构建脚本](https://github.com/pytorch/pytorch/blob/v2.10.0/.ci/docker/common/install_acl.sh#L6-L17)默认使用 ACL v52.6.0，[CPU wheel](https://github.com/pytorch/pytorch/blob/v2.10.0/.ci/manywheel/build_cpu.sh#L83-L98)包含 `libarm_compute.so`。脚本仅从已安装 wheel 的这一文件读取 [ACL 公开版本字符串](https://github.com/ARM-software/ComputeLibrary/blob/007264fa740de5723ebddef16b7bb3657692c088/SConscript#L285-L295)中的版本和 Git 提交，取不到填 `unknown`。默认构建脚本无法证明实际动态链接版本。
3. 在该 ACL 提交中，[BF16 输入输出的固定格式分派](https://github.com/ARM-software/ComputeLibrary/blob/007264fa740de5723ebddef16b7bb3657692c088/src/core/NEON/kernels/arm_gemm/gemm_bf16bf16.cpp#L35-L56)有 A64 和 SVE 两个候选。对于既有日志的 128 位向量，两者宽 12、高 8、K 展开 4。实现使用的 [L1 参数为 32768 字节](https://github.com/ARM-software/ComputeLibrary/blob/007264fa740de5723ebddef16b7bb3657692c088/src/core/CPP/CPPTypes.cpp#L35-L51)。按[默认分块公式](https://github.com/ARM-software/ComputeLibrary/blob/007264fa740de5723ebddef16b7bb3657692c088/src/core/NEON/kernels/arm_gemm/gemm_interleaved.hpp#L686-L749)，半个 L1 除以 `2 × 12` 再向下对齐到 4 得 680，向上取整 `2560 / 680` 得 4 块，均分后每块 640 列。
4. [固定格式 GEMM 每块都合并](https://github.com/ARM-software/ComputeLibrary/blob/007264fa740de5723ebddef16b7bb3657692c088/src/core/NEON/kernels/arm_gemm/gemm_interleaved.hpp#L108-L132)，[非首块追加到既有结果](https://github.com/ARM-software/ComputeLibrary/blob/007264fa740de5723ebddef16b7bb3657692c088/src/core/NEON/kernels/arm_gemm/gemm_interleaved.hpp#L1084-L1117)。单行 [A64 合并](https://github.com/ARM-software/ComputeLibrary/blob/007264fa740de5723ebddef16b7bb3657692c088/src/core/NEON/kernels/arm_gemm/merges/a64_merge_fp32_bf16_8x12.hpp#L1392-L1419)和 [SVE 合并](https://github.com/ARM-software/ComputeLibrary/blob/007264fa740de5723ebddef16b7bb3657692c088/src/core/NEON/kernels/arm_gemm/merges/sve_merge_fp32_bf16_8x3VL.hpp#L1067-L1102)都先展宽旧 BF16，加上当前 FP32 结果，随后转回 BF16 存储。即使预测成立，仍无法据此区分两种指令路径，也不能推断 NPU 的舍入规律。

## 预测结果

[GitHub 52477308240](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52477308240)
的 Neoverse-V3 上，[执行记录](evidence/aarch64/dispatch.txt)确认为 `gemm:acl`。
[wheel 元信息和逐项结果](evidence/aarch64/acl.json)中的 v52.6.0 及完整提交均与上述源码一致。
四段预测与直接调用在投影、激活和下游输出各有 0 项位差。
只在末尾舍入的参考分别有 7508、5283 和 1873 项位差。
因此可用这套分块语义构造该固定输入的同精度替换实验，不能推广为任意权重、线程数或后端的行为。
