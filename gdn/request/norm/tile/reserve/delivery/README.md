# TileLang A2 门控归一化源码包

适用于 [tile-ai/tilelang-ascend](https://github.com/tile-ai/tilelang-ascend/tree/89a9364e47a341fffdd65ed94786b1d4f9b6a78c)
的 `89a9364e47a341fffdd65ed94786b1d4f9b6a78c`。只针对 BF16 单卡 gated RMSNorm，
有效行数为 64 或 1，每行 32 个头、每头 128 列，门控在归一化后执行。
只需验证源码包时使用 Python 标准库和 Git，无需设备。先从交付记录核对压缩包 SHA-256。
`manifest.json` 列出上游提交、原始与修改后摘要、补丁、入口属性行号和两端的证据摘要。

## 在独立副本应用

解压后在包根目录执行。TL 应指向固定提交的干净、独立 TileLang-Ascend 工作副本。
如果已有改动，换一个干净副本，勿强制覆盖。

```sh
set -eu
: "${TL:?请指定独立的 TileLang-Ascend 源码副本}"
KIT="$PWD"
test "$(git -C "$TL" rev-parse HEAD)" = 89a9364e47a341fffdd65ed94786b1d4f9b6a78c
test -z "$(git -C "$TL" status --porcelain)"
python3 verify.py "$TL" original
git -C "$TL" apply --check "$KIT/patches/common.patch" "$KIT/patches/codegen.patch"
git -C "$TL" apply "$KIT/patches/common.patch" "$KIT/patches/codegen.patch"
python3 verify.py "$TL" patched
```

| 文件 | 用途 |
| --- | --- |
| `patches/common.patch` | 修改公共 AscendC 模板。用前 128 项暂存倒数，再把平方工作区让给门控分母 |
| `patches/codegen.patch` | 修改 C++ PreFunctionBody。显式标记且全部 14 个 UB 区间匹配时缩小初始申请 |
| `example/tuned/gdn/kernel.py` | 已应用业务补丁的独立 TileLang 入口，向调用者提供 build 和 arguments |
| `example/base/gdn/kernel.py` 与 `patches/kernel.patch` | 业务核函数原文和零上下文差异，供审查。不能对上游根目录应用这份补丁 |
| `frontend.py` | 调用实际的 TileLang 前端，默认关闭紧凑预留。只生成并核对源码 |

## 重建和使用

必须重建并装载修改后的 TileLang C++ 生成器，并确认设备编译使用同一份修改后的公共头。
按上游该提交的 Ascend 构建说明使用独立安装环境，重新启动进程并隔离旧编译缓存。
仅复制 Python 文件或仅打开属性，原始发行包仍保留 196352 B。不要对其他 PrimFunc 设置此属性。

在具备相应环境的机器上，从包根目录分别执行下列命令检查真实输出。入口不修改 NPU 探测，
不安装插件，不编译设备二进制，也不提交设备工作。两个模式都使用同一份已复用工作区的业务核体。

```sh
TL_TEMPLATE_PATH="$TL/src" python3 frontend.py "$TL"
TL_TEMPLATE_PATH="$TL/src" python3 frontend.py "$TL" --reserve
```

前端先调用 `kernel.build(tokens)`，再根据开关给该函数附加
`fn.with_attr("tl.gdn_norm_16x128_ub", 1)`，随后以原 PassContext 调用
`tilelang.lower`。默认要求原申请，开启要求 58304 B。两种形状的源码摘要必须各自匹配清单，
不匹配时停止交接。实际消费者需用 `kernel.arguments(x, z, weight, out)` 保留调用者的
输出地址及打包 Z 的存储偏移，不能把本包当成自动替换服务的插件。

## 回退

先关闭 `--reserve` 并重新生成内核即可恢复原申请。完整回退还需停用包内业务核体，恢复对应的
原始安装与缓存。对上面同一未再修改的源码副本，从包根目录执行以下命令撤回两份上游补丁。

```sh
set -eu
KIT="$PWD"
python3 verify.py "$TL" patched
git -C "$TL" apply -R --check "$KIT/patches/codegen.patch" "$KIT/patches/common.patch"
git -C "$TL" apply -R "$KIT/patches/codegen.patch" "$KIT/patches/common.patch"
python3 verify.py "$TL" original
```

## 证据与边界

- [双架构生成器](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52664169697)
  在 GitHub 托管 CPU 上重新编译两个真实 C++ 翻译单元，以进程内单独注册的后端连接发行包。
  CPU 验收替换了设备可用性探测。前端属性到达实际 TVM 函数，生成单元与之前归档逐字相同。
- [双架构回放](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52662770783)
  在 CPU 模型检查了 158 个向量任务和 79 行输出。同机两版的 16 次投影、反馈和 21 项计数相同。
  每个任务的源码申请减少 138048 B。未验证完整安装重建、交付入口的设备环境、
  设备编译、实际占用、并发及耗时。工作流只打包和校验，未重复此前的编译与回放。

## 归属

上游代码与业务核函数改编自 Tile-AI 的归一化及激活示例，保留原有通知和 `LICENSE.tilelang`
中的 MIT 条款。生成器文件原始版权为 Copyright (c) Tile-AI Corporation.
独立新增内容的范围见 `LICENSE` 和 `LICENSE-SCOPE.md`。包内不含 TVM、DMLC、
DLPack 源码或二进制，清单仅记录既有验证使用的提交。
