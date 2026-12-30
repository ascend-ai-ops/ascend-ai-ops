# 同步 V2 三组 GDN 图输入源码包

## 入口和验收

对一份独立、干净的 [vllm-ascend 5275f4bf](https://github.com/vllm-project/vllm-ascend/tree/5275f4bf77327d27259ec55a613039cce1b95772) 使用包内 `combined.patch`。配套 [vLLM 82b18633](https://github.com/vllm-project/vllm/tree/82b186332050086d6d5abc711168eef352d83d9a)。补丁已经包含前四档，勿叠加旧包。主机扩展提供长度和图边界，随后 V2 发布行号、块表与槽位。第五档在 `prepare_attn` 中一次读取三组各自的物理页，供主组构建和两组重绑。卷积与递推在同组使用同一页，组间仅共用查询边界和有效长度。

最低要求是两个扩展可加载，开关前后实际分组、状态页、查询、长度及逐步生成 ID 一致，换页后历史和递推状态连续，未选页与缓冲区尾部不变。新包仅复用 GitHub 的 x86-64 与 AArch64 回执，交付时在一个 CPU 上做源码应用和撤回。未验证 NPU 执行、图回放或性能。

## 准备与启用

解压到插件目录之外，核对 ZIP 的 SHA-256 与外部 `three.json`，在解压目录执行。将 `PLUGIN` 设为独立插件源码的绝对路径。使用与 worker 相同的 Linux Python 及 NumPy 开发头和 C++17 编译器，保留原服务与安装环境。

```sh
set -eu
: "${PLUGIN:?请指定干净的插件源码副本}"
kit="$PWD"
test "$(git -C "$PLUGIN" rev-parse HEAD)" = 5275f4bf77327d27259ec55a613039cce1b95772
test -z "$(git -C "$PLUGIN" status --porcelain)"
python verify.py "$PLUGIN" original
git -C "$PLUGIN" apply --check "$kit/combined.patch"
git -C "$PLUGIN" apply "$kit/combined.patch"
python verify.py "$PLUGIN" patched
python build_host.py
export PYTHONPATH="$kit/lib${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import _gdn_lengths, _gdn_graph; print(_gdn_lengths.__file__, _gdn_graph.__file__)'
```

按插件自身构建说明在独立环境安装并确认 worker 加载的源码与两个扩展位置。五项开关默认关闭，在导入时读取。先保留原版对照，再逐项累计启用，每次重启、预热并重新捕获图。禁止在已写入状态的请求中途切换或重试。

```sh
export VLLM_ASCEND_SINGLE_DECODE=1
export VLLM_ASCEND_JOIN_TABLE_SLOTS=1
export VLLM_ASCEND_SINGLE_GDN_GRAPH_INPUTS=1
export VLLM_ASCEND_JOIN_ALIGNED_GDN=1
export VLLM_ASCEND_JOIN_THREE_GDN=1
```

1. 同步 V2 单卡、本地非 PCP，无滑窗、无投机，FULL 解码只有一个未填充的活动项。行映射需持有独立快照。
2. 槽表长度在 512 到 16384，且为 512 的整数倍。核查历史脏行和槽位尾部。
3. 开启对齐前缀缓存，单个解码项使用常驻图输入。已有图尺寸验收为 1、2、4，填充行长度为零。
4. 单组、单状态槽、一个构建器时可合并对齐与图输入。三组配置仍须开启此开关以允许第五档。
5. 实际批次必须是非捕获、非预填充、单 token、图行数 1。要求三个同型且可复用的独立构建器、两个跟随组、同一个更新器。各组间接块表由上游独立分配。只共享逻辑列号，物理页号分别读取。条件不满足时保留原路径。

## 验收范围与撤回

[分组记录](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52678188847) 采用 Qwen3.5-4B 的等页规划，块宽 128、四个请求槽，三个 GDN 组各八层，另有一组全注意力。实际部署要查看规划器结果。三组在位置 127、128 和另一请求的 64 分别读到示例页 `3/5/7`、`11/13/17` 和 `19/23/29`，查询与有效长度均为 `[0, 1]`。页号是夹具输入。主机上一次合并提交保留两次跟随描述符重绑。[主机实测](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52680049512) 使用空设备入口。

[消费记录](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52679429696) 用各组首层核对卷积与递推，最初由夹具复制页。[迁移记录](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52680996506) 改用 vLLM 参考预拷贝，以批次行 0 查请求槽 2，跨列复制后逐组对齐消费摘要。设备插件替代实现、完整模型生成和 NPU 性能需另验。本包不含权重、运行库、编译器或第三方二进制。

只退第五档可取消 `VLLM_ASCEND_JOIN_THREE_GDN` 并重启、重新捕获。要撤销所有改动，先停止实验进程并退出实验环境，恢复原模块搜索路径和服务安装。对未再修改的源码副本在解压目录执行以下命令。

```sh
set -eu
kit="$PWD"
unset VLLM_ASCEND_SINGLE_DECODE VLLM_ASCEND_JOIN_TABLE_SLOTS VLLM_ASCEND_SINGLE_GDN_GRAPH_INPUTS
unset VLLM_ASCEND_JOIN_ALIGNED_GDN VLLM_ASCEND_JOIN_THREE_GDN
python verify.py "$PLUGIN" patched
git -C "$PLUGIN" apply -R --check "$kit/combined.patch"
git -C "$PLUGIN" apply -R "$kit/combined.patch"
python verify.py "$PLUGIN" original
```

`manifest.json` 记录固定版本、前后源码与包内摘要和回执来源。`LICENSE.vllm` 保留 Apache-2.0 条款，原始声明与单独许可继续适用。自有材料范围见 `LICENSE`、`LICENSE-SCOPE.md`。
