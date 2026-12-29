# 鲲鹏 920 单 token GateUp 与 SwiGLU

**假设**。Gate 和 up 使用同一条 2560 元素输入。让两路点积共享每段输入的 NEON 加载和 BF16 展开，可以少做一半输入加载及转换，并省去中间张量的写回和重读。代价是同时维持两条相距 45 MiB 的权重流和更多累加寄存器。两路始终要访问 90 MiB 的 ND 权重，输入本身只有 5 KiB。若权重访问占主导，输入复用可能没有可测收益。

**入口与交接**。[`neon.cc`](neon.cc) 提供单线程 C 接口

```cpp
extern "C" int project(const uint16_t* x, const uint16_t* w,
                       uint16_t* scratch, uint16_t* out, int paired);
```

四个数组存放原生字节序的连续 BF16 位模式。调用方保证容量和独立存储。输入为 2560 个元素，权重为行主序 `[18432, 2560]`，前 9216 行是 gate，后 9216 行是 up。无偏置，无转置或重打包。成功返回 0，模式错误或所需指针为空返回 1。

* `paired=0` 依次投影全部行，往 `scratch` 写 18432 个 BF16，再逐项计算激活。
* `paired=1` 同时计算第 `i` 行和第 `i+9216` 行，分别舍入后直接计算激活。此时 `scratch` 可以为空，不读写其内容。
* 两路均向 `out` 写 9216 个 BF16，供 [下游稠密投影](fixture.py) 计算 2560 个输出。输入、权重、模型消费和计时边界见[交接说明](handoff.md)。

**最低验收**。同一主机上的两路激活逐位一致，基线投影符合独立 BF16 最近偶数舍入参考，配对路径不改写预置工作区。用同一份离散输入跑到下游投影，激活和最终输出均为有限值且相对 L2 误差不高于 0.001。分别记录主机侧投影加激活及含下游层的配对时间。GitHub Arm 机器提供架构代理证据，不能由此推出鲲鹏或昇腾实机收益。

## 原生实现

鲲鹏目标使用 `-O3 -std=c++17 -march=armv8.2-a -mtune=tsv110 -fno-fast-math -ffp-contract=off`。每 8 个 BF16 用一条 128 位加载，低半和高半分别零扩展并左移 16 位后按 FP32 解释。没有使用 BF16 点积指令或 SVE。x86 采用相同宽度的解交织展开，在支持 FMA 的 GitHub 主机上加 `-mfma` 替代 Arm 架构选项。其余构建使用 `std::fma` 逐通道保留相同舍入语义。

每行每次处理 16 列，四个四通道累加器分别承接列号模 16 的固定位置。每个通道用显式 FP32 FMA，先将前两组和后两组分别相加，再将两组结果相加，最后相邻通道两两相加并求和。两种模式的每行运算次序相同。gate 和 up **各自**舍入到 BF16 后再展开，用 FP32 计算 `(gate / (1 + exp(-gate))) * up`，最后再次舍入到 BF16。跨平台的指数函数可能有末位差异，需分别对照参考。

## 配对结果

[原生路径对照](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52474003052)
中先逐位验证两个分支的激活，随后接 vLLM 激活分派与无偏置 CPU 下游层。每个点积都采用相同的
16 个部分和顺序。刻意构造的输入中 8381 个投影值能区分 BF16 最近偶数舍入与截断。
两端激活与下游输出相对各自最近偶数舍入参考均无不同元素。

| GitHub CPU | 原版 → 配对后，含下游层 | 投影与激活节省 | 加入下游层后节省 |
| --- | ---: | ---: | ---: |
| [Neoverse-N2](evidence/host/aarch64/host.json) | 25.27 → 22.15 ms | 20.75% | 12.42% |
| [AMD EPYC 9V45](evidence/host/x86_64/host.json) | 5.75 → 4.80 ms | 26.96% | 15.75% |

每端 21 组交替次序，21 组的线程 CPU 时间均降低。表内时间为各自中位数，百分比取配对比例中位数。
反汇编确认 [Arm 的 FMLA](evidence/host/aarch64/project.asm) 和 [x86 的 FMA](evidence/host/x86_64/project.asm)。
对照版本同样为自写单线程 SIMD 内核。另以 [library.py](library.py) 直接运行未量化的两次 CPU F.linear
作为替换判据，计入新建输出和 Python 进入原生函数的开销。实际部署需区分 CPU 推理和 NPU 推理。

## 用直接调用的库作为替换判据

[首次直接对照](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52474700563)中，
[Xeon 8573C](evidence/library/x86_64/library.json) 通过激活和下游检查，含下游层的
线程时间从 7.61 ms 到 6.10 ms，21 对的配对降幅中位数为 20.32%。
[Neoverse-N2](evidence/library/aarch64/failed.md) 在 9216 个激活中出现 5283 个差异，
按原门槛拒绝替换，不记录速度。

[Neoverse-V3 逐段排查](evidence/diagnose/aarch64/diagnose.json)以整数点积逐行验证 FP32 参考。
任意累加顺序的部分和均可精确表示。配对实现与参考的激活一致，普通原生投影也与其逐项一致。
PyTorch 2.10.0 的直接 BF16 投影有 7508/18432 项不同于最近偶数舍入，10720 项不同于截断。
复制输入形成两行后，第一行结果与单行相同。经激活后仍有 5283 项不同，
相对 L2 误差为 0.00448，最终输出有 1873/2560 项不同，误差为 0.00720，超出 0.001。
仅用 FP32 加法顺序、末次统一截断或 M=1 特例均解释不了该差异。

按 [ATen 的 BF16 分派](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/CPUBlas.cpp#L338-L386)，
下一步只改变本次投影的 oneDNN 开关，保持权重、线程和舍入参考不变。
用库的原始执行记录确认命中的 primitive，按 BF16 表示间隔核查差异。
开关没有使结果恢复时，保留对其他分派的疑问。此步骤不更换性能基线。

[单项开关结果](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52475907768)在
Neoverse-N2 上复现。[oneDNN 执行记录](evidence/dispatch/aarch64/dispatch.txt)显示先对 BF16
权重重排，再以 `gemm:acl` 执行 1×2560 乘 2560×18432，目标为 BF16。
[逐项对照](evidence/dispatch/aarch64/diagnose.json)中，默认路径的 7508 个差异里有
2017 个超过一个 BF16 表示间隔。只在这次投影关闭 oneDNN，投影和激活差异都变为零。
这定位到了分派路径，尚未定位 ACL 内部的确切指令。保留默认配置的否决结果。
不建议因此在应用中全局禁用 oneDNN。带执行记录的单次耗时不参与排名。
