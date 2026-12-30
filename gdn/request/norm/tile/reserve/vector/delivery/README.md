# TileLang A2 门控归一化的混合与纯向量源码包

## 入口与验收

基于[既有源码包](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52665639621)，
沿用 58304 B 的 14 块 UB 布局与普通 FP32 除法。输入为 BF16 单卡 X、打包 Z、权重
和独立输出，每行 32 个头、每头 128 列。只接受 64 行预填充和单行解码。
默认混合模式，`--vector` 显式选择纯向量。两种模式都调用真实 `tilelang.lower`，
核对完整生成源码的 SHA-256、UB 申请和主机启动维度。任何不一致均拒绝交接。

工作流在 x86_64 和 aarch64 上读取同一份原包，核对原包和此前的双架构记录，
验证生成头、全部补丁的应用及撤销，要求压缩包字节一致。
已有 CPU 验收覆盖 79 行 BF16 输出、16 次投影、反馈和 21 项计数。
本次打包不重复编译和回放，也未执行设备编译或性能测量。

## 安装

先核对工作流摘要中的 SHA-256，再在下载目录执行
`sha256sum --check gdn-tilelang-vector.zip.sha256`。解压后进入包根。
设置 `TL` 为 [TileLang-Ascend 固定提交](https://github.com/tile-ai/tilelang-ascend/tree/89a9364e47a341fffdd65ed94786b1d4f9b6a78c)
的独立源码副本路径。源码操作仅需 Git 和 Python 标准库。

```sh
set -eu
: "${TL:?请指定 TileLang-Ascend 独立源码副本}"
test "$(git -C "$TL" rev-parse HEAD)" = 89a9364e47a341fffdd65ed94786b1d4f9b6a78c
test -z "$(git -C "$TL" status --porcelain)"
python3 kit.py "$TL" original
python3 kit.py "$TL" prepare
python3 kit.py "$TL" install
python3 kit.py "$TL" vector
```

如果此前已应用原包的 `common.patch` 和 `codegen.patch`，则从
`python3 kit.py "$TL" reserve` 开始检查，接着执行 `install` 和 `vector`。
检查失败时保留现有改动，换一个独立副本。每一步都会先核对包内文件和源码状态。

| 阶段 | 范围 |
| --- | --- |
| `prepare` | 应用 `patches/common.patch` 和 `patches/codegen.patch`，得到 58304 B 混合模式所需的后端与模板 |
| `install` | 一次应用 `patches/vector.patch` 和 `generated/gdn_vector_units.h`。头文件安装到 `src/target`，包含已授权的两份混合源码和原始许可 |
| `original`、`reserve`、`vector` | 只读核对原始、仅预留补丁、已安装向量支持三种状态，包含生成头的存在性和内容 |

`manifest.json` 记录固定提交、上游各阶段摘要、原包摘要、两个属性所在行、补丁、
生成头和业务核函数的摘要。原包 SHA-256 为
`6bad13bb94caeca5d9cba9c829e7c995dbf2a972d50b49f9ee3ba77cc995a80f`。
业务入口是 `example/tuned/gdn/kernel.py`。另保留 `example/base/gdn/kernel.py`
和 `patches/kernel.patch` 供核对，后者只作用于业务内核副本。

## 构建和选择

按固定提交的构建说明重建并加载修改后的 TileLang C++ 后端。生成器类布局已变，
需要一起重编译生成器与目标注册单元。重新启动进程、隔离旧编译缓存，并使用同一份模板。
在具备相应运行环境的机器上从包根执行下列源码检查。

```sh
TL_TEMPLATE_PATH="$TL/src" python3 frontend.py "$TL"
TL_TEMPLATE_PATH="$TL/src" python3 frontend.py "$TL" --vector
```

两条命令均调用 `kernel.build(tokens)`，设置 `tl.gdn_norm_16x128_ub=1`。
仅第二条同时设置 `tl.gdn_norm_16x128_vector=1`。默认生成混合 1∶2，启动维度为
64 和 1。纯向量模式使用 `__global__ __vector__`，启动维度为 128 和 2。
后端核对 A2、单函数、四个 BF16 参数和完整混合源码。未命中时生成混合版本，
显式要求纯向量的前端会报告不匹配，避免把回退误判为成功。
实际消费者应使用 `kernel.arguments(x, z, weight, out)` 保留原始视图和存储偏移。
本包不自动修改服务配置或提交设备任务。

## 回退

快速回退时移除向量属性、清除相关编译缓存并重新生成混合内核。撤回后端增量时执行
以下命令。撤回前须保留已安装的生成头，若源码或头文件被改动则校验会中止。

```sh
set -eu
python3 kit.py "$TL" rollback
python3 kit.py "$TL" reserve
```

`rollback` 同步移除生成头并恢复旧生成器。若需要回到干净上游，再执行
`python3 kit.py "$TL" restore` 和 `python3 kit.py "$TL" original`。
源码变更后重新构建或切回对应安装，重新启动进程并清除旧内核缓存。
完整回退还需停用包内业务入口。

## 依据与限制

[两种 CPU 上的编译及回放](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52669454550)
使用进程内单独注册的编译器和 CPU 语义模型。交付的 `rt_mod_ascend.cc`
保留正式注册名，打包时仅在内存中还原验证插件使用的注册名以核对历史摘要。
既有回放从真实源码读取启动维度，在纯向量模式让子块编号固定为 0。
按源码配比推导，两个模式各有 158 个 AIV 工作项，纯向量模式预期省去
79 个空 AIC 工作项，主机启动仍为 16 次。这些是调度计划。目标 CANN 的完整重建、
设备编译、公共 TPipe 初始化与缓冲生命周期、实际任务元数据、占用和耗时仍待验证。

## 归属

Tile-AI 生成器、模板及示例改编保留上游 Copyright (c) Tile-AI Corporation.
和 `LICENSE.tilelang` 的 MIT 许可。独立新增内容的适用范围见 `LICENSE`
和 `LICENSE-SCOPE.md`。不含设备二进制或 TVM、DMLC、DLPack 源码。
