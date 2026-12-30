# UPDATE 直接持有调用方的输出

入口沿用 [52662290208](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52662290208)
的共享页请求。两侧 FLA 稳定 ABI 均先应用 [reuse.patch](../reuse.patch)，
候选再应用 [owner.patch](owner.patch)。传给真实 C++ UPDATE 的六个新句柄指向当步的
输入、权重、历史、起止位置、槽号和显式输出。启动器返回后，沿用 [capture.cc](../capture.cc)
消费队列并据描述符调用 CPU 模型。交付 64 行预填充和 15 步反馈的逐步结果，连同
历史、递推、投影、物理槽和保护区检查一并保留。两种 CPU 的同机对照都必须通过。

## 为什么能省一对句柄

[固定 FLA 的输出分支](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/torch_custom/fla_npu/csrc/src/stable_causal_conv1d_common.cpp#L82-L120)
先默认构造 Tensor，再赋成调用方的输出。
[随附的稳定 ABI 头](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/torch_custom/fla_npu/csrc/include/torch_stable_abi/torch/csrc/stable/tensor_struct.h#L35-L70)
默认构造时申请空 AOTI 句柄，还会为 shared_ptr 建控制块。
[PyTorch 2.10 的实现](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/csrc/inductor/aoti_torch/shim_common.cpp)
为这个句柄分配未定义的 at::Tensor 对象，不会分配一份输出数据。

launch 按值接收可选输出。校验模式后，直接移动该局部引用，原调用方及返回值仍持有同一个句柄。
一次初始化只读元信息，沿用尺寸、类型和设备检查，异常时局部引用按作用域释放。
缺省输出依然调用原有 infer_out，含 FN 分头形状分支。这个分支的中间空对象也被消除，
未在本次 UPDATE 验收中运行 FN。无需跨步缓存、修改 schema 或改变设备代码。
补丁应用于固定 FLA 源码根目录，保留上游许可、NOTICE 及 PyTorch LICENSE。
撤回时反向应用 owner.patch 后重建稳定 ABI 动态库即可。

## 分离计数与计时

[verify.py](verify.py) 复用 [replay.py](../replay.py) 的源码校验、真实请求与验收。
[probe.cc](probe.cc) 链接包装 AOTI 创建和释放，按地址逐一核销，按当时已创建的 ACL
描述符数量区分阶段。每次调用都必须满足下表，结果写入产物 owner.json。

| 每次 UPDATE 的观测量 | 仅 reuse | 追加 owner |
|---|---:|---:|
| 首个描述符前的空句柄创建与释放 | 各 1 | 各 0 |
| [工作区](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/torch_custom/fla_npu/csrc/include/stable/exec.h)的空句柄创建与释放 | 各 1 | 各 1 |
| 外部六个句柄的释放 | 6 | 6 |
| 读秩总数及其中输出的次数 | 6 / 1 | 6 / 1 |
| ACL 描述符创建与销毁 | 各 6 | 各 6 |

原有回放两侧的设备模型布局仍有差别，模型在启动器返回后执行，不能用请求总耗时归因给这个补丁。
[计时版](timer.cc) 单独编译，不链接计数包装。取第一步解码的同一批输入，
在时钟外为每次调用从六个原始句柄新建独立 AOTI 句柄并包成稳定 Tensor。
用同线程 CPU 时间计真实 C++ UPDATE 入口到模拟入队的循环，保留元信息读取、参数持有和回调复制。
模拟 ACL 只返回不解引用的标记和零工作区。队列在时钟停止后直接释放。
不包含 Python、外部句柄准备与销毁、观察器、真实 ACL、队列消费或设备运算。
每批 1024 次，预热两对后交替 AB/BA 共十二对，报告原始批时长和配对差的中位数。
计时没有强制加速阈值。该结果不代表 NPU 延迟，也不能推算跳过该入口的图重放收益。

## 双架构结果

[GitHub 52666005146](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52666005146)
每次保留一个工作区空句柄，显式输出对应的空句柄及其释放各省一次。
[Arm](evidence/aarch64/owner.json) 和 [x86](evidence/x86_64/owner.json)
各 12 组配对均同向，主机线程时间每次分别少 51.87 ns 和 54.71 ns（配对中位数）。
时间只覆盖 C++ 启动器到模拟入队。该改动可随功能改动合并，单独为它申请设备不划算。
