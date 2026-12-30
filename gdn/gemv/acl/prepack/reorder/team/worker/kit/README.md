# 鲲鹏候选的 Arm CPU 重排补丁

## 使用边界与验收

只用于固定 [vLLM 82b18633](https://github.com/vllm-project/vllm/tree/82b186332050086d6d5abc711168eef352d83d9a)
的原生 CPU 推理。在 64 行预填、1 行解码、返回 64 行预填时，两个稠密权重在
ACL 的 `BA4b4a` 与 `brg:sve_128` 的 `BA16a32b2a` 间来回切换。
仅在两种目标形状、完整物理描述、无重叠、无嵌套、单线程或固定三线程 OpenMP 上做 NEON 直转。
仍用 oneDNN 完成首次打包和所有矩阵乘。不要为 NPU 上的矩阵乘安装 CPU 补丁。

[上游分派](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/platforms/cpu.py#L734-L771)
根据 BF16、SVE、向量长度和可用扩展选择不同目标。GitHub N2 上测得三个线程、单 NUMA 节点、
`_C_SVE128`。机器名不能证明会选择同一布局。先在拟部署的鲲鹏 CPU 上保留未改版工作进程的
`ONEDNN_VERBOSE=1` 输出。用 `python qualify.py /path/to/worker.log` 离线筛选真实双向切换。
只读本机日志，打印计数。退出 2 表示缺少证据。退出 0 表示观察到目标布局，仍须确认实际
工作进程的扩展、线程与拓扑。只使用单个 worker 的日志，混合进程日志可能假命中。
未命中、仅 NPU 宿主、无 BF16 或稳定单一布局时，不把 N2 的结果计入可预期收益。

## 安装与还原

解压到独立路径，核对外部 `arm.json` 的 ZIP 摘要。从解压目录执行以下步骤。
`VLLM` 应是干净的固定检出，未叠加其他处理器或保留副本补丁。

```sh
set -eu
: "${VLLM:?请指定固定版 vLLM 路径}"
test "$(git -C "$VLLM" rev-parse HEAD)" = 82b186332050086d6d5abc711168eef352d83d9a
test -z "$(git -C "$VLLM" status --porcelain)"
git -C "$VLLM" apply --check --whitespace=error "$PWD/arm.patch"
git -C "$VLLM" apply --whitespace=error "$PWD/arm.patch"
(cd "$VLLM" && sha256sum -c "$OLDPWD/installed.sha256")
```

按当前部署的 Linux Arm CPU 构建流程重建对应原生扩展并重启。包内已在单个实现文件设置两个编译宏，
不再传额外的编译参数。两个权重分别为 2560×18432 与 9216×2560。恢复时先停止相关工作进程，
执行 `git -C "$VLLM" apply --reverse --check "$PWD/arm.patch"`，再移除 `--check` 执行撤回，
重建并恢复原扩展。ZIP 不含动态库、权重或依赖轮子。

## 证据与最低验收

打包器先校验上游处理器、实际构建清单、两组扩展、x86 回退和两次离线请求，
再对新检出应用并撤回单份源码补丁。安装后须先验证每次输入、实际反馈 token、输出、投影摘要保持一致，
矩阵乘实现不变且只剩首次打包。随后关闭详细日志，交替测量相同的请求。只在实机满足这些条件时保留。
[GitHub N2 的两层合成权重请求](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52680174162)
有 8 对，两次生成合计配对节省 16.45%。该数据不代表 32 层模型、鲲鹏或 NPU。许可范围见包内文件。
