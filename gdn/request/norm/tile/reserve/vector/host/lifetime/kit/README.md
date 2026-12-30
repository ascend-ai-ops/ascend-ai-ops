# A2 门控 RMSNorm 修正版源码包

## 入口与验收

从 GitHub 产物 `gdn-vector-kit-x86_64` 下载 `gdn-a2-vector-kit.zip`
和同名的 `.sha256` 文件，执行 `sha256sum --check gdn-a2-vector-kit.zip.sha256`，
将 ZIP 解到空目录后进入包根。安装程序只需 Python 3.10+ 与 Git，离线运行。
每一步检查包内文件、目标修订及受影响文件的摘要，拒绝覆盖已有改动。
两套补丁都从指定版本的干净文件开始，无需历史 ZIP、旧绑定或旧校验器。

打包仅在 GitHub x86 CPU 上进行。从源码重建改动并对照
[双架构编译回执](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52680917964)。
对 ZIP 解出的脚本逐项检查后端、模板、白名单头、可选调用点和最终绑定器的安装与撤回。
保留[原消费者请求](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52673004797)
的数据操作证据。此步骤不重编译、不重放业务、不计时。

## 安装后端与检查生成源码

`TL` 指向 [TileLang-Ascend 89a9364](https://github.com/tile-ai/tilelang-ascend/tree/89a9364e47a341fffdd65ed94786b1d4f9b6a78c)
的独立源码副本。运行以下命令。

```sh
python3 kit.py "$TL" original
python3 kit.py "$TL" install
python3 kit.py "$TL" vector
```

按上游构建说明重编译生成器和目标注册单元，使用同一份已更新的模板，清除旧编译缓存并重启。
在具有配套环境的机器上检查真实生成结果。

```sh
TL_TEMPLATE_PATH="$TL/src" python3 frontend.py "$TL"
TL_TEMPLATE_PATH="$TL/src" python3 frontend.py "$TL" --vector
```

入口为 `example/tuned/gdn/kernel.py`。第一条设置 `tl.gdn_norm_16x128_ub=1`，
保留混合调度。第二条再设置 `tl.gdn_norm_16x128_vector=1`，仅准入精确的两份函数。
新清单校验修正后的生成器、两个纯向量单元和原混合输出。生成检查不执行设备任务。
可直接取用 `generated/prefill.cc`、`generated/decode.cc` 与
`src/tl_templates/ascend/common.h`，仍需上游依赖和 CANN 工具链。
两个核仅保留 58,304 字节 UB，事件由 TPipe 申请并释放，写回后才销毁 TPipe。
启动为 128 和 2 个逻辑块，主机不查询跨核地址。

## 可选服务接入

`ASC` 指向 [vLLM-Ascend 5275f4b](https://github.com/vllm-project/vllm-ascend/tree/5275f4bf77327d27259ec55a613039cce1b95772)。
不叠加旧绑定补丁。

```sh
python3 kit.py "$ASC" install --consumer
python3 kit.py "$ASC" vector --consumer
```

使用更新后的 Python 包并重启。默认仍调用上游 Triton。两个生成单元各自导出
`call`，须分别构建成本地共享库。可信构建记录按源码 SHA-256 关联库 SHA-256。
确认目标设备验收通过后，在单卡 Ascend910B2 的 worker 完成权重加载和设备初始化后、
接收请求前，于图外显式准备每个目标层。

```python
from vllm_ascend.ops.tilelang.gdn_a2_norm import prepare_a2, disable

prepare_a2(layer, {64: (prefill_cc, prefill_so), 1: (decode_cc, decode_so)},
           build_hashes=trusted_build_hashes)
```

仅支持非捕获推理、64 行预填充和 1 行解码。BF16 读出与 Z 为每行 32 头、每头 128 列，
预填充 Z 每行跨 12288 个元素。使用已加载的 BF16 权重、1e-6 和先 RMSNorm 后 SiLU。
当前流上直接写回有效前缀，未命中回退，进入内核后的错误不重试。图捕获走原分支。
设备编译、流顺序、事件、真实权重数值和性能仍待在目标环境中确认。

## 撤回和许可

停止新调用并排空任务，执行 `disable(layer)`。如已安装服务入口，运行
`python3 kit.py "$ASC" rollback --consumer`。随后执行
`python3 kit.py "$TL" rollback`，恢复原安装或重建，清理编译缓存并重启。
撤回只还原受影响源码，编译产物另行切回。

Tile-AI 的后端、模板和算子改编保留 `LICENSE.tilelang`。
vLLM-Ascend 的调用点保留 Huawei 原版权及 Apache-2.0，见 `LICENSE.vllm`。
独立新增材料的适用范围见 `LICENSE` 和 `LICENSE-SCOPE.md`。
