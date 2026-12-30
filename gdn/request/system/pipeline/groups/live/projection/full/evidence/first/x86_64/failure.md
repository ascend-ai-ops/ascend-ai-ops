# 首次 x86 投影比较未通过

[首次任务](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52684915453/job/163047622010)
在位置 127 的第 0 组中止。读出、门值和归一化通过，首次不同为 BF16 输出投影。

- [先前参考](../../../../evidence/x86_64/projection.json)来自 EPYC 9V45，摘要为 `ecdb80404ff43d112e13f11fae7d2a4ebae29ee15f68a06c89b7055e74b3e10d`。
- [此次主机](runner.txt)是 EPYC 7763，摘要为 `5d0a436ff6b4318ac974c9809183e7405bb5216299ff36b1e3d5f7096bf3c08c`。

原比较按架构名选参考，未区分 CPU 型号和实际 BF16 投影实现。
这份失败记录不足以归因到某个算子实现。复测在同进程对同一份读出运行旧原生适配器和新适配器，
保持逐位判定并另存跨主机匹配状态。没有更改提交给 Triton 的补丁。
