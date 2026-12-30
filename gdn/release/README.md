# GDN 候选源码与 GitHub CPU 回执

本目录把已核验的补丁、许可证和回执放在一起。请先运行 `sha256sum -c SHA256SUMS` 核对解压内容。
三个内层 ZIP 均保留原始字节，分别解压到独立目录，依各自 README 操作。没有权重、客户数据或设备二进制。
每个候选可单独撤回。不要将所有开关一起用于第一次测量。

## 先按真实执行路径筛选

| 路径 | 先看什么 | 可选源码 | 不符合时 |
| --- | --- | --- | --- |
| 鲲鹏原生 CPU 推理 | 单个 worker 的 oneDNN 日志是否双向切换 ACL 与 SVE128 布局 | `arm/gdn-arm-worker.zip` 中的 `qualify.py` 和 `arm.patch` | 如果鲲鹏仅作为 NPU 宿主，跳过这项 |
| 单卡 Ascend V2 同步 FULL | 等页规划为三个 GDN 组，单状态槽，非捕获单行解码 | `v2/gdn-v2-three.zip` | 记录实际组数、图形状与命中分支，未命中时不归功于补丁 |
| Ascend 前缀缓存换页 | 128 步边界出现单片 2 MiB 时间状态迁移，无远程连接器 | `migration/wide.patch` | 普通解码不搬页，不纳入收益计算 |
| FULL 图内单行归一化 | 捕获时进入带 Z 和 out 的原 Triton 分支 | `full/decode.patch` | 核对图内程序和写回数，不能靠预热日志判断 |
| 非捕获 A2 前向 | 910B2，BF16，实际进入绑定函数，64 行或单行 | `a2/gdn-a2-vector-kit.zip` | 捕获期保留 Triton。不能与上项合算 |

Arm 与 Ascend CPU 验证相互独立。固定版本为 vLLM `82b186332050086d6d5abc711168eef352d83d9a`、
vLLM-Ascend `5275f4bf77327d27259ec55a613039cce1b95772`、
TileLang-Ascend `89a9364e47a341fffdd65ed94786b1d4f9b6a78c`。
补丁仅用于这些快照。单项试验先从干净副本开始。保留原版和独立构建缓存，切换后重启并重新捕获图。
两个独立增量都以 vLLM-Ascend 源码根为基准。可先在包根执行以下检查。

```sh
set -eu
: "${PLUGIN:?请指定固定的插件源码副本}"
test "$(git -C "$PLUGIN" rev-parse HEAD)" = 5275f4bf77327d27259ec55a613039cce1b95772
test -z "$(git -C "$PLUGIN" status --porcelain)"
git -C "$PLUGIN" apply --check --whitespace=error "$PWD/migration/wide.patch"
git -C "$PLUGIN" apply --check --whitespace=error "$PWD/full/decode.patch"
```

选择单个文件，移除命令中的 `--check` 应用。迁移开关为 `VLLM_ASCEND_GDN_WIDE_PRECOPY=1`，
归一化开关为 `VLLM_ASCEND_GDN_TRITON_DECODE=1`，均须在导入前设置。
先停实验进程，再取消相应环境变量。撤回源码用同一命令加 `--reverse`，先检查再执行。
原始许可与独立授权继续有效。

## 首次真机的决策顺序

1. 先看未修改版本的实测调用。若主机排队和输入准备处于关键路径，先测 V2 三组输入。
   确认长度、请求行、每层页索引、换页后的历史及实际生成 token 一致，再测逐 token 墙钟。
2. 用能经过位置 127 和 128 的连续请求测单片迁移。分别看换页与普通步，记录真实循环、临时区和队列重叠。
3. 在同一图模式对比原版和单行 Triton。检查编译产物、图中内核和输出写回。只有明确存在非捕获
   前向时，再单独安排 TileLang 的 SDK 编译、事件、流和数值验收。不要为命中候选强制关闭生产图。
4. 使用同一进程配置、硬件、权重、输入和采样设置。数值按同机原版核对，计时与诊断分开。
   记录冷启动、预热、首 token、逐 token 和吞吐。不满足状态一致性先退回，耗时没有改善也不推广。

`evidence` 中的 JSON 按实验保存。Arm 请求用两层合成权重。Ascend 只验证 CPU 端入口、代码生成和
同步替身。图管理器的回放目标是 CPU 回调。不存在 NPU 计时或鲲鹏实机结果。
