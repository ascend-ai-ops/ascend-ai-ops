# 同步 V2 单请求源码包

## 入口和验收

针对 [vllm-ascend 固定快照](https://github.com/vllm-project/vllm-ascend/tree/5275f4bf77327d27259ec55a613039cce1b95772)，
配套 [vLLM 接口](https://github.com/vllm-project/vllm/tree/82b186332050086d6d5abc711168eef352d83d9a)。
运行同步 V2 本地输入准备，单卡，无投机，四个请求槽，前缀缓存按块对齐，图尺寸 1、2、4。
先调主机长度和图边界，再发布当前行号及输入，按组准备块表和槽位，最后准备 GDN 图输入。
同一物理状态页依次供卷积和递归更新使用。用 64 个提示 token 和随后 15 步解码核对
输入、位置、状态页、投影和下一轮采样。目标设备还要逐步核对实际生成的词表 token。

本包只包含插件差异、两个主机扩展的源码、只读检查工具和相应许可。不要叠加旧插件包。
不含 FLA、TileLang 编译器、归一化替换、模型权重或硬件依赖。GitHub CPU 上的路径以
合成张量验证，真实硬件的图、队列与延迟尚未验证。manifest.json 给出已验证的提交、
分项补丁摘要、两种架构的交接证据及文件前后摘要。打包步骤不重跑性能实验。

## 准备与撤回

在解压目录使用与目标 worker 相同的 Linux Python、NumPy 开发头及 C++17 编译器。
将 PLUGIN 指向一份独立、干净的插件副本。先保留原服务环境。打包脚本不会操作外部安装。

```sh
set -eu
: "${PLUGIN:?请指定插件源码副本}"
kit="$PWD"
python verify.py "$PLUGIN" original
git -C "$PLUGIN" apply --check "$kit/combined.patch"
git -C "$PLUGIN" apply "$kit/combined.patch"
python verify.py "$PLUGIN" patched
python build_host.py
export PYTHONPATH="$kit/lib${PYTHONPATH:+:$PYTHONPATH}"
```

按插件自己的构建说明在独立环境中安装修改后的版本，核对 worker 加载的模块路径。
主机扩展使用独立顶层模块名 `_gdn_lengths` 和 `_gdn_graph`。先单独验证它们。
之后逐行累计启用下表开关，每次更改后重启进程、重新预热并捕获图。
不要在写入了历史状态的同一请求内切换或重试。所有开关均在导入时读取，默认关闭。

| 开关设为 1 | 准入条件 | 应观察到的交接 |
| --- | --- | --- |
| VLLM_ASCEND_SINGLE_DECODE | 未填充的一行 FULL 解码，无提示尾项 | 行号以标量传入，新映射保留独立快照 |
| VLLM_ASCEND_JOIN_TABLE_SLOTS | 本地非 PCP，无滑窗，槽表为 512 的整倍数且在 512 到 16384 范围内 | 一次提交更新表、历史脏行及完整槽位尾部 |
| VLLM_ASCEND_SINGLE_GDN_GRAPH_INPUTS | 允许完整图，单个活动解码项，已有对齐索引，图容量 1、2 或 4 | 三段原地址固定，填充项长度为 0 |
| VLLM_ASCEND_JOIN_ALIGNED_GDN | 上一项已开启，仅一个 Mamba 组、构造器和状态槽，一个未填充活动项 | 合并对齐收集和图输入，仍发布对齐索引 |

回退一档可取消末项开关。撤销所有修改时先停止实验进程、退出实验环境，清除四个开关及
本次构建的模块搜索路径。对未作其他修改的副本执行以下命令并恢复原版安装。

```sh
set -eu
kit="$PWD"
python verify.py "$PLUGIN" patched
git -C "$PLUGIN" apply -R --check "$kit/combined.patch"
git -C "$PLUGIN" apply -R "$kit/combined.patch"
python verify.py "$PLUGIN" original
```

`LICENSE.vllm` 保留上游 Apache-2.0 条款。自有材料范围见 LICENSE 与 LICENSE-SCOPE.md。
上游文件已有声明、代码来源与单独许可继续适用。
