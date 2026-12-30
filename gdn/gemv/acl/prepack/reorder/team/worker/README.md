# Arm CPU worker 的两次离线请求

## 入口与交付

从固定 [vLLM 82b18633](https://github.com/vllm-project/vllm/tree/82b186332050086d6d5abc711168eef352d83d9a) 源码和已按同一版本构建的 Linux Arm CPU 扩展启动。用以下命令运行一个离线 LLM。第一个参数是专用空目录或上次生成的同一配置目录，第二个参数是此次生成的验收记录。

```sh
python request.py MODEL_DIR RESULT.json
```

脚本在本地写出两层 `qwen3_5_text` 配置。保留 4B 目标的隐藏宽度 2560 和中间宽度 9216，使用一层 GDN 和一层全注意力。词表缩至 4096。输入来自两个固定的 64 项整数序列，权重由 vLLM 的 dummy loader 创建。只验证业务通路和底层投影，不测试完整 32 层、真实检查点质量或线上吞吐。

## 交接与最小验收

1. 真实调度器把首请求交给同一 CPU worker，生成两个 token。首个生成 ID 必须实际进入位置 64 的单行解码。第二个请求另用 64 个 ID，只生成一个 token。核对模型三次前向的输入 ID、位置和返回 ID。
2. 加载完成后通过 [worker 扩展](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/worker_base.py#L370-L395) 和字符串 RPC，在实际两个 MLP 的 GateUp、Down 上挂临时观察器。只在每次目标投影的前向期间观察 PyTorch 分派。保留原算子的输出，检查投影层返回同一缓冲区。结束后撤掉 hook 并关闭引擎。
3. 每次前向都须观测四次 `_C::onednn_mm`，三次合计 12 次。要求四个独立 handler 按层复用，输入和输出均为有限 BF16，尺寸匹配，模型使用 TP1 和 Arm ACL 扩展。结果只保存进程内顺序编号，不保存指针。
4. `RESULT.json` 的 `requests` 保存返回 token ID，`forwards` 保存模型收到的合成 ID 和位置，`events` 保存投影尺寸、内核名、句柄编号及输入输出的 SHA-256，`worker` 记录平台、运行库、线程和实际装载的扩展。单次 `verified` 表示上述请求内检查通过。基线和候选必须分别启动，随后对照 `requests`、`forwards` 和 `events`。两次使用的输入不同，不能要求首尾输出相同。
5. oneDNN 实际选择的 MatMul 实现、打包布局和重排次数由外层以 `ONEDNN_VERBOSE` 日志交叉核实。这里记录的是 PyTorch CPU 算子标识。即便两个版本返回的 token 完全一致，未核对投影摘要和布局也不能判定重排替换成功。本脚本不计时。

## 依赖和运行范围

使用 Python 3.12。构建依赖取固定版 [requirements/build/cpu.txt](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/requirements/build/cpu.txt)。[本目录依赖](requirements.txt) 按该版 [CPU](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/requirements/cpu.txt) 和 [common](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/requirements/common.txt) 的离线 Python 导入需求选取，固定 Torch 2.14.0+cpu 及 Transformers 5.27.0。安装时需可用的 PyTorch 官方 CPU 索引。子集保留上游版本范围，实际解析版本由外层归档。禁用第三方插件、遥测和远程模型加载，排除 Anthropic SDK，不引入 API 服务。请在隔离环境里用已编译源码的根目录作为 Python 搜索路径。

使用默认 CPU 多进程执行路径和自动绑核。四核单 NUMA 的 N2 在 TP1、无 KV 传输时预期 worker 有三个线程。显式限制 KV 缓存和并发，禁用前缀复用与额外的 JIT 预热，保留正常的加载、后处理、注意力、残差、采样及反馈流程。N2 实验只能证明该 CPU 上的路径，鲲鹏仍需独立核对 ISA、拓扑和 oneDNN 分派。

## 通过的真实请求

[从源码构建](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52674375590)的
[清单](build/evidence/aarch64/build.json)显示两版仅 `_C_SVE128.abi3.so` 改变。
[离线推理](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52678456012)
在 N2 的 0、1、2 三核执行。对照[原版](evidence/aarch64/original.json)和
[候选](evidence/aarch64/candidate.json)，第一次生成 `[95, 95]`，第二次生成 `[191]`。
首个 95 进入位置 64。两版三次实际前向、12 个投影输入和输出均相同。
[逐项验收](evidence/aarch64/worker.json)确认两侧仍是十二次矩阵乘，64 行用 ACL，
1 行用 SVE128。oneDNN 重排事件从 12 降为 4，仍有 4 次首次打包，8 次换形由直接转换完成。
构建及真实请求均只使用 GitHub CPU。合成权重的返回值仅用于检查调度与反馈。
