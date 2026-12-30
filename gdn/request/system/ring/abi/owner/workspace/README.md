# UPDATE 只在需要时构造工作区句柄

从[双架构请求 52666005146](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52666005146)接续。
入口仍为显式传入输出的 FLA 稳定 ABI UPDATE。CPU 请求用共享页完成 64 行预填充和 15 次反馈。
验收保留逐步历史、递推、投影、输出和选中通道的同机对照，以及描述符、真实张量和额外工作区的生命周期检查。

## 零字节从何而来

固定版 [tiling 判断](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_host/causal_conv1d_tiling.cpp#L165-L194)
只给有缓存和初始状态的 FN 请求同步区与快照。UPDATE 走
[写入零](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_host/causal_conv1d_tiling_validation.h#L63-L68)
的分支，[UPDATE 内核](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d_update.h#L31-L45)也不使用传入的工作区。
这些源码只说明算子请求。最终 ACL GetWorkspaceSize 还可能包含运行库开销，需在目标设备读取实际返回值。

[原启动器](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/torch_custom/fla_npu/csrc/include/stable/exec.h#L471-L501)
总会先构造空 Tensor。即使 ACL 返回非零，仍会先创建这个空句柄，再用
[真实字节张量](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/torch_custom/fla_npu/csrc/include/stable/acl_meta.h#L466-L477)替换。
因此两种返回值均可少调用一次 AOTI 空对象创建和一次配对释放。不能据此扣减设备空间。

## 应用和回退

在固定 FLA 根目录依次应用 [reuse.patch](../../reuse.patch)、[owner.patch](../owner.patch)
和 [workspace.patch](workspace.patch)。保留原始许可证、NOTICE 和稳定 ABI 头文件的许可。
新开关默认关闭。启用时统一定义 `FLA_STABLE_DEFER_UPDATE_WORKSPACE=1` 并重建稳定 ABI 动态库。
移除该定义并重建即可回退。

只有卷积调用点在启用时传入额外标记。先前输出检查保证只有显式输出的 UPDATE
会延迟构造。无输出的调用仍会构造原空对象。其他算子传入普通元信息，编译期保留原始 Tensor
类型。ABI 注册、算子名、参数次序、入队及回退代码不变。

[队列所有权约定](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/torch_custom/fla_npu/csrc/include/stable/exec.h#L336-L352)
要求工作区由发起调用的栈帧持有，到入队返回或同步提交完毕后释放。描述符仍由队列持有。
不把工作区移到消费线程。设备安全性继续依赖同流提交顺序，本实验不验证设备分配器或线程竞争。

## 最小验收

[工作流](../../../../../../../.github/workflows/gdn-abi-workspace.yml)调用 [verify.py](verify.py)。
两侧都应用同一套源码，只有候选开启新宏。[观察补丁](observe.patch)只作用于临时复制的 CPU 适配器。
在同一条请求中，第 2 步解码模拟 ACL 要求 4096 字节，其余 14 次报告零。
4096 是为覆盖非零分支而选取的输入，没有测得设备上的实际大小。

- 每次都核对六个外来句柄的释放、六份描述符的创建和销毁、调用返回后的一次队列消费。
  原有的输出空句柄仍须为零。工作区空句柄的创建和配对释放都应由每步一次降为零。
- 零字节时不得分配真实工作区，回调收到空指针。非零时两版须各调用一次真实
  `aoti_torch_empty_strided`，核对一维 CPU 字节张量的容量、取址及入队期间的存活。
  按对象地址核对其在提交线程、入队之后、启动器返回之前释放。回调仅核对长度和释放状态，
  不访问已释放的 CPU 字节缓冲。
- 产物 `workspace.json` 保留逐步计数。本轮不计时，不把图重放视为重复经过 C++ 启动器。

## 双架构回执

[GitHub 52669308644](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52669308644)
的 [Arm](evidence/aarch64/workspace.json) 和 [x86](evidence/x86_64/workspace.json)
均通过 14 次零字节和一次注入的 4096 B 分配。15 次 UPDATE 的工作区空句柄创建、
释放各省 15 次。非零分配保留一次，释放顺序通过，不能推断 ACL 实际返回的字节数。
