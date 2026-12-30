# 固定版 Arm worker 的编译交接

入口为[原版 vLLM](https://github.com/vllm-project/vllm/tree/82b186332050086d6d5abc711168eef352d83d9a)
的 CMake CPU 构建和同版本 Python 模型加载器。验证目标是确认[三线程重排](../README.md)
在完整扩展里是否被真实的两层 Qwen3.5 离线推理调用。现有数据是四个浮点注册与合成 MLP，
不能代替这一步。只使用 GitHub 托管 Linux Arm。无客户权重或模型下载，不跑服务端口。

1. 按固定提交取 vLLM、ACL 和 oneDNN。使用匹配 CPU wheel 的 Torch 2.14，
   按当前 CPU capability 只构建一个 C++ 后端、spinloop 和 fs_io_C。
   沿用上游对 ACL 的静态编译，限制并发。禁止复用早期 Torch 2.10 目标文件。
2. 基线和候选共用一次构建。首次按原版源码构建，第二次只加
   [处理器补丁](../../blocked.patch)、[私有重排头](../../ArmBlockedReorder.h)、
   [并行增量](../team.patch)与两个编译宏。Ninja 应只需重建 helper 并重新链接。
   缓存限本仓库的实验分支，存储两个本机构建结果、许可及来源摘要，避免消费者调整时重编依赖。
   不发布二进制。构建成功本身没有业务结论。
3. 由两个独立进程各用对应的同名原生扩展。以真实调度两次短请求的返回 token ID、
   每次实际输入、投影、线程与 oneDNN 事件为准。未出现目标形状或布局时记录未命中。
   同样输入在候选入口出现差异时否决。此处不比较耗时。

[上游 CMake](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/cmake/cpu_extension.cmake#L311-L455)
使用 ACL v52.6.0，固定 oneDNN 9c5be1cc。Python 与 C++ 来自同一次检出。
保留上游原始文件、版权声明和许可。自有内容的授权范围见仓库根目录。
