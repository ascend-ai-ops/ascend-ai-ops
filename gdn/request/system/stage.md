# Ascend V2 分阶段源码交接

固定 [vllm-ascend 5275f4bf](https://github.com/vllm-project/vllm-ascend/tree/5275f4bf77327d27259ec55a613039cce1b95772)。
入口为 V2 本地 `prepare_inputs`，主机先生成长度快照和图边界，单行内核再准备位置、
输入和 logits 索引。GDN 读出经带门控的归一化交给投影。可选视图改变的是预填充时卷积的输入。
补丁包不替换递推、状态索引、编译器或 TileLang 实现。

GitHub CPU 上用以下命令一次核对所有层的组合，包括默认不分发的视图层。

```sh
python gdn/request/system/stage.py "$RUNNER_TEMP/stage" --through view
```

省略 `--through` 时止于 `norm`。首轮上机选 `--through host`，以后每层各用一个新目录。
加 `--source /path/to/vllm-ascend` 时只读本地的相对路径，缺文件或摘要不符即停止，
无需 Git 元数据。省略时仅向官方 GitHub 按固定提交取所选的 Python 文件。
工具只用 Python 标准库和 Git，无需导入插件、PyTorch 或 CANN。输出目录须不存在且在输入树外。

## 交付和验收

- `original/` 和 `candidate/` 是稀疏对照树，供 GitHub 在同一架构核对实际消费的文件。
  两树保留原始声明和 [Apache-2.0](../../LICENSE.vllm)。该许可与固定插件的 LICENSE 逐字节一致。
  归一化保留 Tri Dao、FLA 和 Triton 的来源，单行内核保留 vLLM 贡献者声明。
- `manifest.json` 记录补丁顺序、各自摘要、相对路径及前后 SHA-256。新文件的 `before` 为 null。
  `combined.patch` 相对**干净的同版插件根**，已含新增的 Python 文件。打包时在第三份临时树
  用 `git apply` 重新生成候选并逐字节比较。交付前对独立副本执行 `git apply --check`，
  核对原文件摘要，应用后再核对 `after`。不同阶段各自从同一干净版本开始，禁止叠加合并补丁。
- 主机两份源文件在 `native/`，随包单独构建。在目标 Linux 环境执行
  `python "$RUNNER_TEMP/stage/build_host.py"`，需 C++17、CPython 开发头和该 Python 的 NumPy。
  将生成的 `lib/` 加入每个 worker 的 `PYTHONPATH`，核对两模块的 `__file__` 均来自本次构建。
  稀疏树不能直接用作完整插件安装。打包器不修改外部插件树，也不安装或启动服务。

| 截止层 | 命中条件与交接 | 回退 |
| --- | --- | --- |
| [host](../../lengths/graph/README.md) | 同步、单卡、无推测、`use_upstream_inputs=False`。先走长度再走 FULL 纯解码图边界。核对快照及整个查询缓冲。 | 从导入路径移除两扩展。只移除 `_gdn_graph` 可保留长度。 |
| [single](../single/README.md) | 导入前设 `VLLM_ASCEND_SINGLE_DECODE=1`，容量四，已捕获的一行 FULL 解码图，每请求一个 token。检查位置、输入、填充和采样索引。 | 清除此变量。未命中图边界时走原输入内核。 |
| [norm](../norm/README.md) | 无梯度、有 out、匹配的 BF16 门控归一化自动使用特化，检查写回和投影。 | 无环境开关，换回 `single` 层。 |
| [view](../packed/README.md) | 仅 TP1、64 行纯预填充、无捕获。须先核实装载的 FLA 与 CANN 确实向卷积传入 12288 的行距，再按链接设置 `VLLM_ASCEND_GDN_STRIDED_FLA_REV`。固定镜像偏旧，保持关闭。 | 清除此变量。卷积可能已改变历史，禁止在同一状态上重试。 |

每次切换都重启 worker 并重新捕获图。先确认部署的 vLLM 父类接口、实际调度和命中情况，
再用同一输入和采样配置比较 64 个提示 token 后 15 步的物理状态、输出 token 和生成内容。
任何输出不符都退回前一层。打包自检只证明源码交接，不能证明 CPU 消费、NPU 正确性或加速。
