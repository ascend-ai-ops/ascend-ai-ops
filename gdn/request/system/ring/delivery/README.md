# FLA 单行 UPDATE 的四档源码

面向 [flashserve/flash-linear-attention-npu 56d1c7cb](https://github.com/flashserve/flash-linear-attention-npu/tree/56d1c7cbdb2813baad733545493803deb24afeca)。
只修改 C++ 设备头。两份原始头文件的版权为 Copyright (c) 2025 Tianjin University, Ltd.
保留 BSD 3-Clause 声明及上游许可和 NOTICE。此包与 V2 插件源码包独立，不能对插件根目录应用。

## 使用与回退

`manifest.json` 记录提交、许可、文件摘要、编译宏及每档对应的 GitHub CPU 记录。
给每个候选使用一个未修改的独立 FLA 副本，在解压目录执行下列代码，FLA 指向该副本根目录。
`verify.py` 只读取和核对文件。下面的第三个 git 命令会修改指定副本。

```sh
set -eu
: "${FLA:?请指定独立 FLA 副本}"
stage=events
python3 verify.py "$FLA" original
git -C "$FLA" status --short
git -C "$FLA" apply --check "$PWD/$stage.patch"
git -C "$FLA" apply "$PWD/$stage.patch"
python3 verify.py "$FLA" "$stage"
```

每份补丁相对同一干净版本，选一份即可。只有为独立构建设置清单中该档的全部宏才启用。
更换产物后重启并重新捕获图。回退时恢复原版产物和原始环境，重新建立状态。

| 阶段 | 改动 | 上机前核对 |
| --- | --- | --- |
| events | 合并历史读等待 | 仅限 910B2，确认 Arch22、非推测、有效三行历史。核实 MTE2→V 事件可覆盖前序搬运 |
| rows | 再合并权重和历史读写 | 核实 16 个 512 列任务、槽距 4096、状态行距 8192、页距 24576 项。确认最终 DMA 指令与字节数 |
| tile | 再选用紧凑更新模板 | 确认命中槽距 512、UB 间隙零的版本，核对实际缓冲分配、二进制体积和额外分支 |
| hybrid | 再允许三行卷积与递推状态共用一槽 | 保留页内连续，实测 BF16 页距至少 24576 项且为 16 的倍数。检查页首 32 字节对齐、槽号有效和同槽递推区域未受损 |

混合槽中，若页距超过 24576 项，rows 和 tile 按设计回退。优先验证 events，
再独立验证 hybrid。核对前端传入的 stride 与实际物理视图一致，记录隐式复制和回写。
第四档 CPU 验收采用合成槽，不能推断部署的填充量。

只能在核实卡型、源码和实际装载的 wheel 后进入设备阶段。Arch22 同时覆盖多种芯片。
每次先看未修改的单行请求是否命中该实现。随后对照相同输入和模型、此前预填充已建立的状态，
逐步核对卷积、全部缓存页与输出 token，再分开记录设备执行、每步延迟和吞吐。
任一阶段未命中或出现位差时停止扩大范围。CPU 回放没有验证 CANN 编译、设备并发或加速。
包内不含设备二进制或客户数据。
