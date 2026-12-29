# 单请求 GDN 候选补丁

适用版本为 [vLLM-Ascend 5275f4bf](https://github.com/vllm-project/vllm-ascend/tree/5275f4bf77327d27259ec55a613039cce1b95772)。
在 `manifest.json` 查看本包截止层和每个源文件的摘要。每份补丁都是累积版本，
仅选择一份，在一份干净的固定版源码副本中应用。保留修改前的原始环境。
配套上游 vLLM 接口使用 `82b186332050086d6d5abc711168eef352d83d9a` 快照，
尚未验证实际 NPU 软件栈。测试前核对版本和服务是否命中同步 V2 本地输入准备，
单卡、容量四、无草稿、单行 FULL 解码图。

在解压目录执行以下命令。把 PLUGIN 指向干净的插件源码副本，使用与目标 worker 相同的
Linux Python、NumPy、开发头和 C++17 编译器。运行一次构建脚本生成 lib 目录。

```sh
set -eu
: "${PLUGIN:?请先指定干净的 vLLM-Ascend 源码副本}"
bundle="$PWD"
git -C "$PLUGIN" apply --check "$bundle/combined.patch"
git -C "$PLUGIN" apply "$bundle/combined.patch"
python build_host.py
export PYTHONPATH="$bundle/lib${PYTHONPATH:+:$PYTHONPATH}"
```

按正常流程构建或加载修改后的插件，验证 worker 直接加载这次构建的两个扩展。
脚本不会构建、发布或重启插件。包含的层按以下顺序累积。

- host 启用主机长度快照与图边界。去掉两个扩展的搜索路径并重启 worker 可回退。
- single 在导入前设置 `VLLM_ASCEND_SINGLE_DECODE=1` 才启用单行输入核。清除此项可回退。
- norm 对满足条件的 BF16 推理态 out= 调用自动特化。回退请改用 single 包的独立副本。
- view 只有部署方确认 FLA 的非连续输入支持、实际算子传参及设备行距后，才能显式声明
  `VLLM_ASCEND_GDN_STRIDED_FLA_REV=56d1c7cbdb2813baad733545493803deb24afeca`。
  固定镜像的 FLA 早于该源码，保持关闭。清除此项回退。

本包不含模型或设备代码产物。CPU 对照只检验接口、输出与编译结果。上机要先比较完整请求的
输入、状态和输出，再独立记录 CPU 准备、设备提交和 token 延迟。任何不符时换回原始环境。
