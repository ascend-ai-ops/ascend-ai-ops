# Arm 解码 worker 的首次 BF16 权重布局

## 入口、交接与验收

在 GitHub `ubuntu-24.04-arm` 上复用[外层构建环境](../README.md)。
下列命令要求构建目录尚不存在或为空。

```sh
export OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE
python gdn/gemv/acl/prepack/probe/build_pair.py "$RUNNER_TEMP/prepack"
```

[构建脚本](build_pair.py) 保留外层的 `libprepack.so` 和 `build.json`。
两份处理器各自与同一份 `libdnnl.a`、同一个工作区管理器目标文件及
[支持多行的驱动](driver.cc) 链接，得到 `liboriginal.so`、`libcandidate.so`。
每个库用单独的 Python 进程核对 SHA-256 和导出函数，摘要写入 `pair.json`。
调用方也应分进程加载，隔离 oneDNN 和 vLLM 的缓存。

保留[原 C 接口](../README.md)，另提供
`int prepack_rows(void* h, const uint16_t* x, uint16_t* y, int m)`。
输入和输出是互不重叠的连续 BF16 矩阵 `[M,K]` 和 `[M,N]`，M 只允许 1 或 64。
成功返回 0，失败返回 -1 并可立即读取 `prepack_error()`。
`prepack_run` 仍处理单行。只在同一线程上串行使用句柄。切换行数时，先前取得的
权重地址可能失效。

[消费程序](sequence.py) 执行无偏置 GateUp、BF16 eager SwiGLU、Down，
交付每一步的 `[M,2560]`。按[验收顺序](handoff.md)检查三段逐位一致、
两层执行的实际乘法 primitive、打包字节数、初始化和首次调用各自的重排。
仅当解码首步确实少做重排时，才对比构造加首步的成对耗时。
另查 64 → 1 → 64 的切换，出现额外重排就排除混合场景。
这里不推断热态吞吐、完整服务的启动耗时、鲲鹏实机或 NPU 收益。

## 源码边界

[原始日志](../evidence/aarch64/dispatch.txt)显示该 GitHub Arm 上热态使用
`brg:sve_128`。即使编译时启用 ACL，实际执行 primitive 也可能由 SVE 实现。
[初次地址变化](../evidence/aarch64/hot.json)是待验证的重排线索。

[补丁](probe.patch)仅作用于
[vLLM 82b18633 的浮点构造函数](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/csrc/cpu/dnnl_helper.cpp#L401-L428)。
显式设置 `-DVLLM_ARM_BF16_DECODE_PROBE=1`，且编译目标是启用
`VLLM_USE_ACL` 的 AArch64 时，仅为 BF16 输入、权重和输出、原始连续
`[N,K]` 权重的两组形状选用 M=1 探测。两组 `(N,K)` 分别为
`(18432,2560)` 和 `(2560,9216)`。所有其他情况保留 M=128。
此开关按编译单元生效，无法区分同形状的其他层或预知调度顺序，故只面向
首次调用为单行的独立解码 worker。

[运行时描述符检查、重排和缓存](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/csrc/cpu/dnnl_helper.cpp#L441-L499)
保持原样，换形时仍允许临时分配新的打包区。补丁没有增加常驻权重副本，
也没有改变量化处理器、矩阵乘算法、激活或舍入。

## 首次调用与换形边界

[GitHub 52483770700](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52483770700)
使用 [Neoverse-N2](evidence/aarch64/runner.txt) 同一个逻辑核，
[同一份 oneDNN](evidence/aarch64/pair.json) 和两个独立进程。两种请求顺序中，
GateUp、BF16 eager SiLU 乘法和 Down 的结果都逐步逐位相同。实际的矩阵乘与权重用量不变。

| 处理器构造及首次单行调用 | 原版线程时间中位数 | 候选线程时间中位数 |
| --- | ---: | ---: |
| 构造并打包两份权重 | 43.00 ms | 68.95 ms |
| 第一轮 MLP | 78.70 ms | 8.42 ms |
| 每次构造加首次调用 | 121.89 ms | 77.42 ms |

[九组配对记录](evidence/aarch64/probe.json)的线程时间合计全部下降，配对降幅中位数
36.83%，墙钟降幅中位数 36.81%。各列独立取中位数，不能直接相加。
[原实现](evidence/aarch64/original.txt)先打包为 BA4b4a，再在首次 M=1 时转换到
BA16a32b2a。[按 M=1 探测](evidence/aarch64/candidate.txt)直接选择后者，
少重排 90 + 45 MiB 权重，代价是初次构造变慢。只保留首次使用即为单行的独立解码 worker。
计时进程和库缓存已热身，每组重建权重处理器。没有测整机冷启动或稳定解码收益。

**否决混合模式。** 从 64 行预填充开始、连续解码 15 次再回到 64 行时，
原版总计六次打包或重排，候选八次。M=64 实际用 gemm:acl，M=1 用 brg:sve_128。
因此混合服务保留原有的首选布局，另行检查两种布局间转换本身。
