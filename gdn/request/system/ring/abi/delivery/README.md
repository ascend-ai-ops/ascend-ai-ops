# FLA 单行 UPDATE 的稳定 ABI 源码包

入口是 vLLM Ascend V2 的显式输出 UPDATE。FLA 的 C++ 启动器把真实 PyTorch 张量转换为描述符，向 ACL 提交卷积，调用方继续使用原输出和原地更新的历史页。这个包只改变启动器构造元信息和管理句柄的方式。预期保留每步历史、递推、投影和反馈结果。

交付物为 `gdn-fla-stable-abi.zip` 和包外的 `delivery.json`。最小验收使用三轮双架构归档核对增量补丁和生产文件的 SHA-256。GitHub 在独立临时目录解压 ZIP，从上游原版分别应用每一档，核对两个目标文件，再撤回并逐字节比对原件。打包阶段不编译、不重放业务请求、不计时。

## 选一档应用

仅面向 [flashserve/flash-linear-attention-npu 56d1c7cbdb2813baad733545493803deb24afeca](https://github.com/flashserve/flash-linear-attention-npu/tree/56d1c7cbdb2813baad733545493803deb24afeca)。先对照可信的 `delivery.json` 核验 ZIP 的 SHA-256。解压到源码树之外，在解压目录使用 Git 和 Python 3。将 `FLA` 指向独立、干净、未暂存修改的固定版源码根目录。

```sh
set -eu
: "${FLA:?请指定独立的 FLA 源码根目录}"
python3 stage.py "$FLA" verify
python3 stage.py "$FLA" apply owner
```

`apply` 后的档名可选下表任一项。每份补丁均相对原版，不能叠加。前两项在重新构建并装载稳定 ABI 动态库后直接生效。第三档源文件包含前两项，工作区优化默认关闭。只有在稳定 ABI 构建中统一添加 `-DFLA_STABLE_DEFER_UPDATE_WORKSPACE=1` 才启用它。该宏与运行时环境变量无关。

| 源码档位 | 累计改动及本档新增观测 | 已归档 GitHub CPU 请求 |
| --- | --- | --- |
| reuse | 复用显式输出的元信息，每次 UPDATE 对输出的读秩从 2 次降至 1 次 | [52662290208](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52662290208) |
| owner | 包含 reuse，直接移动按值传入的局部输出引用，每步少创建和释放一对空句柄 | [52666005146](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52666005146) |
| workspace | 包含 owner，开启宏后只在显式输出 UPDATE 中延迟工作区构造，每步再省一次空句柄创建和释放 | [52669308644](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52669308644) |

## 一步撤回源码

```sh
python3 stage.py "$FLA" rollback
```

命令按两个目标文件的摘要识别已应用的档位，反向应用同一份累计补丁并核对原版。遇到未知内容会拒绝覆盖。脚本只改工作区，不能撤销已提交的变更，也不会替换正在运行的库。切换档位前先撤回。在线回退应切回保留的原版产物和配置，重启进程、重新捕获图并重建请求状态。

## CPU 证据与上机条件

三轮已有的 Arm64 和 x86-64 请求均采用 64 行预填充与 15 步反馈。验证使用 FLA 随附的 PyTorch 2.9.0 稳定 ABI 头和 PyTorch 2.10.0 CPU 运行库。ACL 由延迟消费描述符的 CPU 实现代替。最后一轮模拟 14 次零字节及一次 4096 字节的返回，后者实际分配 CPU 字节张量并在入队后由提交线程释放。设备上需要读取 ACL 实际返回值。没有验证设备分配器、异步竞争、无显式输出的 FN 或 NPU 性能。

本包独立于 V2 插件补丁和 `ring/delivery` 的设备头文件补丁。后者的四档改动由 CPU 模型验证，均未随本包交付。只在 FLA 根目录应用。上机先确认装载了目标稳定 ABI 库并记录实际进入启动器的次数。若图重放绕过启动器，就不能把构图时少掉的调用按每个 token 计算。再核对描述符偏移与步长、提交和回调的生命周期、真实缓存页、相同输入下的逐步输出与 token。任一项不符即回退。

## 来源与许可

`manifest.json` 列出固定版本、输入补丁摘要、各档文件摘要、启用宏、归档记录与制品标识。只包含差异、校验工具、声明和清单。没有第三方二进制、完整上游实现、测试观察器或客户数据。

FLA 原创代码遵从上游 BSD 3-Clause 声明，Copyright (c) 2026 Tianjin University。原始 `LICENSE`、`NOTICE`、`LICENSES/` 和随附 PyTorch 的 `torch_custom/fla_npu/csrc/include/torch_stable_abi/` 下的许可、来源说明及原清单在包内保持原路径。PyTorch 清单描述上游头文件，包中未复制这些头文件。保留 CANN 许可与归属，具体范围按文件级声明和上游 NOTICE 处理。仓库自有材料的许可及适用范围见包内 `ascend-ai-ops/`，不改变上游授权。
