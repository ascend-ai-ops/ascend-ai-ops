# 两个 A2 纯向量核的主机启动

## 入口、交接与最小验收

[GitHub 双架构工作流](../../../../../../../.github/workflows/gdn-vector-host.yml)运行
`python -u gdn/request/norm/tile/reserve/vector/host/check_host.py results`。
复用[纯向量后端的构建入口](../run.py)，在已验证的 C++ 生成器上应用
[host.patch](host.patch)。分别编译完整生成器和目标注册单元，链接固定 wheel 的
TVM、TileLang 库，从真实 `tilelang.lower` 的 Ascend 入口生成源码。
沿用临时插件的私有注册名，交付补丁不改正式注册名。

- 仅允许通过[原有纯向量白名单](../vector.patch)的两份函数改变。旧式混合 1∶2
  的两份完整源码和只改变 epsilon 的拒绝样例都必须逐字节保持原状。
- 纯向量预填充和解码与[已验证的生成单元](../evidence/generated/)逐字节核对。
  只允许移除旧运行时头文件、查询与局部变量、设备函数末尾形参及其对应启动实参。
  核体、TPipe、事件、14 块 UB、四个指针顺序、外部 `call` 声明、当前流和 128/2
  的启动维度必须保持不变。白名单之外仍沿用原主机逻辑。
- 读取同架构[请求回执](../consumer/evidence/)，确认原单元摘要、模板、调用点、
  独立反馈和填充尾部。复用[已完成的请求](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52673004797)，
  不重新执行归一化、投影、递推或计时。任一不符时拒绝向后传递新源码。

## 为什么删除查询

[华为 CANN 9.2.0 发布说明](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/softwareinst/releasenote/9.2.0/release-notes_en.md)
在 Runtime 废弃项中列出 `rtGetC2cCtrlAddr`，从 8.5.0 起废弃，计划于
2026 年 12 月 30 日之后的版本移除。确有同步地址需求时，官方提供
`aclrtGetHardwareSyncAddr`。这两份纯 AIV 核体均未读取同步地址。
原[主机入口](../evidence/generated/decode.cc#L100-L106)每次启动都查询地址。
按原请求的 1 次预填充、15 次解码计，每层少发出 16 次查询，仍提交 16 次内核。
这是源码调用数，未采集设备时延。

## 交付与回退

[生成器增量](host.patch)基于
[TileLang-Ascend 固定提交](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/target/codegen_ascend.cc#L1134-L1162)
和已经安装的[纯向量源码包](../delivery/README.md)。先按旧包说明完成 `kit.py` 的
`vector` 检查，再从本目录对该副本执行下面的操作。修改只涉及
`src/target/codegen_ascend.cc`，沿用原有两个显式属性，默认混合模式保持原样。

```sh
set -eu
git -C "$TL" apply --check --whitespace=error "$PWD/host.patch"
git -C "$TL" apply --whitespace=error "$PWD/host.patch"
```

采用新的后端时重建并重新加载 C++ 模块，清除旧编译缓存。旧包的校验器和
`frontend.py` 仍锁定历史文件。加入本补丁后，使用本目录的工程验收和下列新摘要。
不要将新生成单元登记为旧包产物。

1. `gdn-vector-host-aarch64` 和 `gdn-vector-host-x86_64` 两份产物的 `host.json`
   均需显示 `stage=verified`。核对两端的 `kernels.*.sha256`、`body_sha256`、
   `binding_patch` 和 `binding`。各自以同一份旧生成源码为基准，只允许四处确定的删改。
2. 两个 `.cc` 文件由真实后端生成。配套的 `binding.patch` 只更新旧版
   [绑定器](../consumer/binding.py)中的两条源码摘要及其说明。先按
   [调用点安装说明](../consumer/README.md)安装原适配器，再从解压后的工作流产物目录
   执行 `git -C "$ASC" apply --whitespace=error "$PWD/binding.patch"`。
   工程验收会在独立副本应用并撤回这两份补丁。
3. 在目标 SDK 下重新构建两份独立的设备库，用本次生成源码的摘要关联各自受信任的本地构建摘要。
   外部仍为四个指针和当前 `aclrtStream`，设备核只接收四个指针。
   [图外准备](../consumer/README.md#设备准备)、调用时读取当前流、未命中时回退的逻辑保持不变。
4. 撤回前停止新调用并等待已有任务完成，停用适配器。在各自原目录执行
   `git -C "$ASC" apply --reverse "$PWD/binding.patch"` 和
   `git -C "$TL" apply --reverse "$PWD/host.patch"`。恢复配套的后端和旧设备库并重启。

GitHub CPU 只执行生成器构建和源码交接。目标 CANN 的完整编译、设备符号解析、
实际流顺序和数值仍待验证。此补丁原样保留 TPipe 和事件管理，不能据此确认释放后
继续取缓冲区的合法性或硬编码事件编号的安全性。
保留 [Tile-AI MIT 许可](../../../../../../LICENSE.tilelang)及
[仓库许可范围](../../../../../../../LICENSE-SCOPE.md)。

## 双架构结果

[GitHub 52676956890](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52676956890)
在 [Arm](evidence/aarch64/host.json) 与 [x86](evidence/x86_64/host.json) 均通过。
两端生成的 [prefill.cc](evidence/generated/prefill.cc) 和 [decode.cc](evidence/generated/decode.cc)
逐字节相同。核体不变。按既有请求的调用次数，生成源码中的查询由 16 次变为 0 次。
设备侧性能未知。

[库内 binding.patch](evidence/generated/binding.patch) 仅把原始补丁的空白上下文行规范为空行。
补丁 SHA-256 为 `399d194fce0320a8e7a62f532d5ae765f7441c05f026ef5873b903980f52d84c`。
工作流产物的原始补丁摘要见 `binding_patch`。两份补丁应用后的模块摘要均为
`8c9cb6f8b963dc9ba49986b4fc9a935b7f6fa6136ce5ed86db5b900b569ad4b0`。
