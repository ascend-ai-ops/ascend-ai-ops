# 由图缓冲把两项元数据传到 UPDATE

只在图回放的临时检出目录使用。在仓库根、运行图请求前应用一次。

```sh
git apply --whitespace=error gdn/request/system/ring/abi/graph/ring-input.patch
```

[补丁](ring-input.patch) 调整延迟回调及 [shared.build](../../rows/tile/hybrid/shared.py)
最后应用的适配补丁。两个 CPU 模型均依次应用 `model.patch`、`check.patch` 和修改后的
`slot-model.patch`，随后 [replay.main](../replay.py) 将桥接调用替换为稳定 ABI 入口。
此时须从图回放进入，不单独执行共享页脚本。原有 FLA 头文件和设备补丁不变。

- 图缓冲提供单位步长的 int32 查询边界 `[0, 1]` 和单元素 int32 槽号 `[3]`。
  回调以描述符的存储首址和偏移还原地址，逐个核对原视图指针，将两者直传每个 Task 的 Init。
  取消任务内的边界数组和槽号副本。
- [上游单行二维解码](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_host/causal_conv1d_tiling_validation.h#L545-L572)
  在边界数等于批量加一时保留 inputMode 2。该模式[从序号构造窗口](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d.h#L1249-L1288)。
  因此观察器在 Init 后通过上游 ReadQueryStartLoc 核对两个端点。这个读取只用于验收。
- [Process](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_kernel/causal_conv1d.h#L1382-L1419)
  自行读取缓存索引。每步 16 个任务各须从传入地址读取槽号 3 恰好一次，
  再沿用原有的历史读写、邻槽保护和逐步反馈验收。位置不符或漏读时请求失败。
