# 在 GDN 的现有输出缓冲区选择 A2 门控 RMSNorm

## 入口和验收

[consumer.patch](consumer.patch) 只在固定版 vLLM-Ascend 的
[有 Z、无 norm-scatter 分支](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L1402-L1427)
增加一次选择。未准备的层继续调用原 `self.norm.forward_oot`。准备后也只允许当前进程、
当前层及原权重对象和地址。写入范围为 `core_attn_out[:num_actual_tokens]`。
[后续投影](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L731-L749)
仍按缓冲区总行数展平为每行 4096 列，尾部保持上游填入的零。

最小验收见[交接约定](handoff.md)。同一台 GitHub CPU 上，两条路径分别驱动
64 行预填充和 15 次单行解码。比较真实调用点传给投影的地址、BF16 内容、反馈和后续状态。
额外验证一行有效、四行投影的尾部以及关闭后的原分支。CPU 回放使用合成权重，
不能推断真实模型输出、NPU 数值或速度。

## 安装与撤回

取 [vLLM-Ascend 固定提交](https://github.com/vllm-project/vllm-ascend/tree/5275f4bf77327d27259ec55a613039cce1b95772)
的干净副本。以下命令从本目录执行，`ASC` 指向该副本根目录。不要叠加 Triton 补丁。

```sh
set -eu
test "$(git -C "$ASC" rev-parse HEAD)" = 5275f4bf77327d27259ec55a613039cce1b95772
GDN="$ASC/vllm_ascend/attention/gdn.py"
MOD="$ASC/vllm_ascend/ops/tilelang/gdn_a2_norm.py"
test "$(sha256sum "$GDN" | cut -d' ' -f1)" = 1eb17a21e46ed74c1dbbd54f5444b3a25131d79deb204b6cb4693e8a680c5caf
test ! -e "$MOD"
git -C "$ASC" apply --check --whitespace=error "$PWD/consumer.patch"
cp binding.py "$MOD"
git -C "$ASC" apply --whitespace=error "$PWD/consumer.patch"
```

让 worker 使用修改后的 Python 包并重启。只安装补丁时不会加载任何设备库。
要停用，先停止该层的新调用并等待已有任务完成，在图外调用 `disable(layer)`。
要撤回源码，在同一目录保留上面的环境变量，执行以下命令后重启。

```sh
set -eu
cmp binding.py "$MOD"
git -C "$ASC" apply --reverse --check "$PWD/consumer.patch"
git -C "$ASC" apply --reverse "$PWD/consumer.patch"
rm "$MOD"
```

## 设备准备

首版只放行单卡 Ascend910B2 的非捕获推理。层权重加载完成、当前设备初始化完毕后，
在 worker 接收请求前显式准备。沿用[向量交付包](../delivery/README.md)的已修改模板和
[清单](../delivery/evidence/aarch64/delivery.json)中 `manifest.generated.*.vector` 的两份源码。
使用受信任的目标 CANN 工具链将[预填充](../evidence/generated/prefill.cc)和
[解码](../evidence/generated/decode.cc)分别构建为两个本地共享库。两个文件都导出
`void call(x, z, weight, out, aclrtStream)`，不能合并到同一链接单元。

```python
from vllm_ascend.ops.tilelang.gdn_a2_norm import prepare_a2, disable

prepare_a2(layer, {
    64: (prefill_cc, prefill_so),
    1: (decode_cc, decode_so),
}, build_hashes=trusted_build_hashes)
```

`trusted_build_hashes` 来自受信任的构建记录，以生成源码 SHA-256 为键、对应库的 SHA-256
为值。使用不可变的本地构建目录，每次更换库后重启进程。绑定器核对两个摘要和两库独立性，
然后以各自的局部句柄加载并解析符号。摘要只能核对文件，构建记录必须保证来源与 ABI。
准备失败显式报错，层保持关闭。请求内不下载、编译或加载库，不缓存流指针。
图捕获期间始终保留原路径。每次命中时传入当前 [torch_npu 流的底层指针](https://github.com/Ascend/pytorch/blob/v2.9.0/torch_npu/csrc/npu/Stream.cpp#L103-L109)。
进入内核后异常直接传播，不能再调用 Triton 覆写。生成的入口没有状态返回值，
成功提交也不保证设备执行成功。仍需验证目标 SDK 编译、链接、流顺序、错误反馈和实际设备结果。

## 参数与 CPU 回放

[binding.py](binding.py) 遵循[交付版视图契约](../../../kernel.py#L27-L45)，无需在服务进程导入 TileLang。
只接受无梯度、单卡非交错 Q/K 各 16 头、V/Z 各 32 头、头宽 128。使用实际
[`norm.eps` 与门控配置](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1061-L1075)，
要求 `eps == 1e-6`、先归一化后 SiLU 或 Swish、无偏置和分组。
直接使用已加载的连续 BF16 权重 `[128]`。按 FP32 计算
`((x * (1 / sqrt(sum(x²) / 128 + eps))) * weight) * (z * sigmoid(z))`，最后用 CAST_RINT 写 BF16。

X、Z、out 同设备同为 BF16 `[T,32,128]`。X、out 连续，out 的整个底层存储必须与三个输入分离。
Z 从当前视图首地址开始，末两维步长为 `(128,1)`，64 行时行步长为 12288 个元素。
不再重复添加 8192，也不在最后一行后扩展。设备侧要求地址对齐 32 字节且为
[普通存储格式](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/utils.py#L569-L578)。
任何前置条件不满足均在写入前返回原路径。

在 CPU 上用 `prepare_replay(layer, {64: prefill_fn, 1: decode_fn}, current_stream=get_token)`。
每次调用取一次 `get_token()`，返回 `None` 表示未就绪。两函数签名相同，
均为 `fn(x2d, gate2d, weight, out2d, token)`，直接写 out2d，不依赖返回值。
X 和 out 的视图均为 `[32*T,128]`，gate 视图为 `[6080,128]` 或 `[32,128]`。
预填充每隔 96 个头行只读取其中的 32 个有效行。

原始 vLLM-Ascend 文件保留 Huawei 版权声明与
[Apache-2.0 许可](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/LICENSE)。
生成源码和模板保留 [Tile-AI MIT 许可](../../../../../../LICENSE.tilelang)。
独立绑定代码的授权范围见[仓库说明](../../../../../../../LICENSE-SCOPE.md)。

## 独立请求结果

[GitHub 52673004797](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52673004797)
的 [Arm](evidence/aarch64/feedback.json) 和 [x86](evidence/x86_64/feedback.json)
均通过。同机两端各自生成下一步输入，16 步的卷积历史、递推输出、物理页、
归一化、投影和选择全部一致。位置 73 读入 1604，选出 2393，位置 74 读入 2393 后选出 1286。
这里的通道来自本次合成请求，不能替代另一份[舍入反例](../../../../native/README.md)。
核收到的 Z 视图偏移为 8224 个 BF16 元素，包含前哨兵的 32 项和本行 8192 项 QKV。
候选共执行 158 个 AIV 工作项，写入 323584 个元素。另取一份解码结果，四行投影时后三行
全零，关闭后退回原实现。两台机器的四行投影摘要不同，比较以同一机器为单位。
此处无设备二进制、图回放或设备数值承诺。
