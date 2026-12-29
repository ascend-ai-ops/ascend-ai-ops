# FLA 逐行解码卷积的历史数据同步

## 生产入口

只接[单请求回放](../README.md)的 15 次解码卷积。预填充先建立三行历史，后继每步传入
当前 BF16 QKV、宽度四的卷积权重和物理页索引。输出 BF16 `[1,8192]` 和更新的历史
继续供分组递推和下一步使用。保留查询边界、页面填充、投影和采样反馈。

1. 固定插件 [gdn.py](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L986-L1002)
   从 [fla_npu](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L24-L28)
   调用 `causal_conv1d_update`。无预填充和推测，一条活跃请求，一行图。
   [元数据](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn_attn_builder.py#L735-L759)给出两个查询边界和一个缓存行号。
   `null_block_id=0`，有效请求用物理页 3。
2. 单独固定 FLA [56d1c7cb](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/README.md#L37-L50)。
   [稳定 ABI 包装](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py#L1321-L1349)
   收到 `out` 后直接返回。[C++ UPDATE](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/torch_custom/fla_npu/csrc/src/stable_causal_conv1d_update.cpp#L52-L68)
   传 `runMode=1`、`headNum=0`，没有接受 token 数。
   [公用入口](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/torch_custom/fla_npu/csrc/src/stable_causal_conv1d_common.cpp#L82-L119)
   复用输出。此处没有额外的结果复制。
3. [形状解析](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_host/causal_conv1d_tiling_validation.h#L291-L303)
   将二维 UPDATE 设为 `inputMode=2`、`batch=seqLen=1`。查询边界长度 2
   [不会改成变长模式](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_host/causal_conv1d_tiling_validation.h#L545-L583)。
   `maxQueryLen` 只在变长模式写入，不能用它识别此分支。若 AIV 数至少 16 且 UB 能容纳
   4096 档，[短序列选择器](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_host/causal_conv1d_tiling_planner.h#L60-L138)
   在 8192 的整数分块中选 512，得到 16 块。序列长度 1 不触发长序列再拆分。
4. [算子入口](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d.cpp#L25-L34)分派到
   [UPDATE](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d_update.h#L56-L74)，Arch22 调用
   [ProcessDefault](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d.h#L1332-L1419)。解码窗口给出真实长度 1。
   [空页](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d.h#L1272-L1292)在进入任务前跳过。
   UPDATE 直接令 `hasInit=true`。历史来自有效的卷积缓存，不能用预填充的
   `tilingData_->hasInitialState` 代替。设备只知道有缓存，调用方须保证缓存已建立。

## 改动与最低验收

[InitRing](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d.h#L399-L438)从 GM 向 UB 的槽 0、1、2 读历史，
再向槽 3 读当前行。环总计五槽。两批搬运同属 MTE2，之间没有消费历史的向量指令。
[RunSeq](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d.h#L482-L536) 在第一次读任一槽之前等当前输入事件。
因此用后一对 MTE2→V 事件覆盖前四次搬运。保留权重转换与 UB 重用间的 V→MTE2，
也保留输出写入、历史更新和任务末尾的屏障。GM 字节数不变。

- 对照必须运行真实 UPDATE 调度和环访问。记录各事件两端及对应的 UB 可见性。
  条件满足的通道块只少一对 `SetFlag/WaitFlag`，16 块每步少 16 对。
  两版逐步比较所有通道、历史、未选页和下游输出。空页不得读写。
  宏关闭或不满足条件时事件顺序须与原版相同。
- `source.prepare(root)` 下载并核对五份上游头文件及许可，返回原版和候选
  `causal_conv1d.h` 路径。只在私有目录应用 [ring.patch](ring.patch)。
  两版均可直接包含邻近的 `causal_conv1d_update.h`。CPU 回放提供 AscendC API 的替身，
  不能证明实际流水线顺序、事件开销、编译后的分支成本或设备加速。

## 开关、回退与许可

默认关闭。只给已核实的 910B2 独立构建添加 `-DFLA_GDN_A2_MERGE_RING_EVENT=1`。
[上游设备编译选项](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_host/CMakeLists.txt#L15-L27)关闭自动同步。
[Arch22 同时覆盖 A2 和 A3](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/cp/merge_fwd_bwd_kernel/docs/design.md#L5)。
`__NPU_ARCH__ == 2201` 不能识别 910B2，必须在构建和装载侧核对实际机型，禁止共用开启版产物。
未核实机型、装载版本、有效历史或设备事件依赖时沿用原包。回退时恢复原包并重启进程。
这份 FLA 提交与插件镜像的已装 wheel 没有等同关系，补丁也不进入插件分层包。

五份头文件均有天津大学 2025 年版权和 BSD 3-Clause 文件头，原样保留。
[许可](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/LICENSE)和[归属说明](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/NOTICE)按文件区分适用条款，
下载目录同时保留两份许可全文。唯一修改为 `InitRing` 内受限的事件等待。

BSD 3-Clause License

Copyright (c) 2026 Tianjin University

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## 结果

[GitHub 52491531677](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52491531677)
将固定版 FLA 的五份头文件和 [CPU 事件模型](ring.cc)一起编译。两版使用同一个
单行 worker、连续预填充 QKV、原始非原地替代递推和特化归一化。
[Neoverse-N2](evidence/aarch64/ring.json) 与 [Xeon 6975P-C](evidence/x86_64/ring.json)
各自的 16 次输入、卷积、缓存、投影和反馈一致，未选择的三页未被写入。
两端反馈首项 1727，最后一项 2428。相对[前一版 CPU 卷积](../README.md)，
两端的卷积、历史、递推读出和反馈全部复现。x86 运行换机后五次投影摘要有差异。

每个解码步 16 个任务，共核对 32768 个环元素。每步的 SetFlag 和 WaitFlag 均由
112 次降至 96 次，其中 MTE2→V 各从 48 降至 32 次。当前输入的等待额外放行
48 个历史槽，15 步少 240 对事件。GM 仍读取 16384 B 输入、65536 B 权重、
49152 B 历史。读写 DMA 各为 128 和 64 次。计算模型使用未收缩的 FP32 乘加和
主机 SiLU，不能证明设备舍入、队列并发、事件覆盖或延迟。宏关闭及其他设备路径
没有单独执行，开启前需复核实际编译产物。
