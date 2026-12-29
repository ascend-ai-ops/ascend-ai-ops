# vLLM AArch64 预打包权重的单请求对照

## 入口、交接与验收

在 GitHub `ubuntu-24.04-arm` 上，使用已安装的 PyTorch 2.10.0+cpu、
Git、CMake、Ninja 和 G++。构建并发固定为 2。运行调用方时先导入 torch，
设置 `torch.set_num_threads(1)`，在同一进程内加载生成的库。

```sh
export OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE
python gdn/gemv/acl/prepack/build.py "$RUNNER_TEMP/prepack"
```

上层用两份连续 BF16 权重分别创建 GateUp 和 Down 处理器。固定单请求、
无偏置，输入 `[1,2560]`，GateUp 输出 `[1,18432]`，经 SwiGLU 得到
`[1,9216]`，再将相同的 Down 处理器用于两路，比较最终 `[1,2560]`。
在计时前逐位比较投影、激活和最终输出。CPU eager 的
[SiluAndMul](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/layers/activation.py#L128-L159)
在 Arm 上对 BF16 gate 执行 `F.silu` 后再与 BF16 up 相乘。
使用 FP32 激活的旧对照和 Inductor 编译后的舍入都需单独判断。

创建和首次 M=1 执行放在计时外。在独立诊断进程用 `ONEDNN_VERBOSE=1`
核对两层实际执行的 primitive、是否发生后续重排以及权重布局是否稳定。
任一项位差、未命中目标后端、热态仍有重复重排时停止性能归因。
若对照已经消除收益，或候选要求每步解包或额外常驻一份权重，否决直接替换。
该实验只覆盖 GitHub Arm 上的原生处理器，不能代表整机服务、鲲鹏实机或 NPU。

## C 接口

`$RUNNER_TEMP/prepack/libprepack.so` 使用 C ABI。指针在 ctypes 中传
`c_void_p`，输入输出均由调用方持有。设置每个函数的 `argtypes` 和
`restype`，避免截断 64 位句柄。

| 函数 | 返回与约束 |
| --- | --- |
| `void* prepack_create(const uint16_t* w, int n, int k)` | 原始连续 `[N,K]`。只接受 `(18432,2560)` 或 `(2560,9216)`，空指针表示失败。创建完成可释放原权重。 |
| `int prepack_run(void* h, const uint16_t* x, uint16_t* y)` | 输入 K 个、输出 N 个 BF16，互不重叠。0 成功，-1 失败。 |
| `size_t prepack_bytes(void* h)` | 当前权重描述符的字节数，0 表示失败。 |
| `int prepack_is_nd(void* h)` | 内部权重与原始 `[N,K]` 行序相同返回 1，不同返回 0，失败返回 -1。 |
| `const void* prepack_storage(void* h)` | 权重的借用地址，失败返回空。只记录前后是否相等。仅当布局相同且大小相符时可以按 ND 只读访问。下一次执行或销毁前结束借用。 |
| `void prepack_destroy(void* h)` | 每个有效句柄释放一次。 |
| `const char* prepack_error()` | 在同线程的失败调用后立即读取，ctypes 返回类型用 `c_char_p`。 |

调用串行进行。处理器及共享工作区遵循上游生命周期。地址相同不能证明内核内部
没有重新打包。需结合热态执行日志判断。

## 构建依据与差异

- [CPU 分派](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/layers/utils.py#L900-L929)
  将 `weight.t()` 和缓存容量 32 交给
  [原生封装](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/csrc/cpu/dnnl_kernels.cpp#L497-L594)。
  桥按此填写参数，直接调用未修改的
  [MatMulPrimitiveHandler](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/csrc/cpu/dnnl_helper.cpp#L401-L544)。
  M=128 的初始布局探测、M=1 的描述符重查、重排和缓存均由原处理器完成。
  本对照跳过 Torch 算子注册、Tensor 包装和完整 vLLM 调度。
- [固定 vLLM 构建配置](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/cmake/cpu_extension.cmake#L311-L453)
  使用 [oneDNN 3.12.0](https://github.com/uxlfoundation/oneDNN/blob/9c5be1cc59e368aebf0909e6cf20f981ea61462a/CMakeLists.txt#L53-L57)
  和 ACL v52.6.0。单独静态构建该 oneDNN，启用 ACL、OpenMP、MATMUL 和 REORDER。
  复用 [PyTorch wheel 的动态 ACL](https://github.com/pytorch/pytorch/blob/v2.10.0/.ci/docker/common/install_acl.sh#L6-L17)，
  需版本和提交都与 [ACL 头文件](https://github.com/ARM-software/ComputeLibrary/tree/007264fa740de5723ebddef16b7bb3657692c088) 匹配。
  vLLM 原构建使用 CMake 静态 ACL，wheel 使用 SCons 动态 ACL，不能假定编译选项相同。
- [上游 utils.hpp](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/csrc/cpu/utils.hpp#L61-L88)
  中的 L2 查询依赖 [Torch 2.10 尚未提供的接口](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/cpu/Utils.h)。
  因此只从同提交提取处理器实际依赖的
  [ScratchPadManager 声明](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/csrc/cpu/utils.hpp#L121-L144)
  和 [实现](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/csrc/cpu/utils.cpp#L91-L114)，
  保留原分配、扩容和 `TORCH_CHECK`。源码在构建目录保留上游许可。

构建只从三个固定 GitHub 上游获取指定提交，不安装额外软件、不拉取子模块。
成功生成的 `build.json` 记录来源和二进制摘要。缺少依赖、版本不符或链接失败均中止，
不切换为其他线性层。构建记录本身不代表业务链路已经通过。

## 热态结论

[GitHub 52480705487](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52480705487)
在 [Neoverse-N2](evidence/aarch64/runner.txt) 构建了[同一版处理器](evidence/aarch64/build.json)。
即使二进制启用 ACL，四次[热态矩阵乘](evidence/aarch64/dispatch.txt)实际均选择
`brg:sve_128`，使用 `BA16a32b2a` 布局。两层首次 M=1 都更换了存储地址，
之后地址稳定，连续两次调用未看到任何 oneDNN reorder。权重字节数没有变化，
但无法直接按原始行序读取。

[逐位对照](evidence/aarch64/hot.json)否决分段舍入 NEON 的直接替换。
GateUp 的 18432 项中有 7508 项不同，eager 激活的 9216 项中有 5197 项不同，
Down 的 2560 项中还有 1770 项不同。没有计时。旧结果只适用于未预打包的
PyTorch 直接调用。这里的首次切换只由地址变化提示，需要使用包含构造和首次执行的日志，
才能量化重排与尝试改变探测形状。
