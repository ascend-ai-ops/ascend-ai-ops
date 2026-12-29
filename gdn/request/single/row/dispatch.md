# 单行解码的动态状态池行号

**可在现有单行分支中替换。** 仅限同步单卡、V2 本地输入、容量四、无草稿与推测、
无并行分片、已捕获的一行 FULL 纯解码。读本步主机行号作为 Triton 动态标量，
在同一次提交中写出新的设备映射并取出设备位置和上次采样。
目标是每次解码少一次 8 字节映射的 H2D 提交。标量仍需传入内核，设备也多一次映射写入。

## 调用与图边界

1. [Ascend 的调度入口](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_runner.py#L1004-L1060)
   沿用父类[按批次顺序生成的 np.intp 数组](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/model_runner.py#L1511-L1573)。
   读取最终 `batch_req_state.idx_mapping_np`，切勿按请求编号或物理缓存页号推算。
   [Ascend 入口](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_runner.py#L1367-L1378)在 `use_upstream_inputs=True` 时绕行。
2. [Ascend 调用父类](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_runner.py#L869-L894)后，
   [真实请求每步先执行 prepare_inputs 和 prepare_attn](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/model_runner.py#L2056-L2084)，
   随后才进入 [FULL 图回放](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/model_runner.py#L2302-L2312)。
   [捕获阶段](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/cudagraph_utils.py#L867-L909)使用单独的
   [dummy 输入](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/cudagraph_utils.py#L969-L998)，捕获的是模型前向。
   [Ascend 的 run_fullgraph](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/aclgraph_utils.py#L131-L172)
   在此前已备好注意力元数据。当前单行准备内核在图外逐步提交，可以改变行号。
   如果外层另行捕获输入准备，动态标量仍可能在重放时固定，此时必须回退。

## 首次访问与类型

- [原复制](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_runner.py#L1126-L1133)调用
  [async_tensor_h2d](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/utils/torch_utils.py#L779-L805)，保留 NumPy 类型，
  可能先经锁页暂存。[长度扩展](../../../lengths/lengths.cc)也接受 int32，
  所以即使命中它，仍应检查本机 `np.int64`、形状 `(1,)` 和行号范围 `[0,4)`。
  只在原 [single](../single.patch) 条件成立时创建单独的 `torch.empty(1, dtype=torch.int64, device=self.device)`。
  在 `expanded_idx_mapping = idx_mapping` 之前完成选择，保留两字段指向同一对象。
  每步新分配，保留主机数组和上步私有快照。未命中时保留原复制及类型。
- [前置设备读者](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_runner.py#L1201-L1261)包括自适应重排、草稿行展开、
  提示填充。前两项由主机分支排除。最后一项重新比较已计算提示量和提示长度，
  与父类计算 `has_prefill` 同源。即使单 token 提示尾部被允许走解码图，
  也必须保留 `not has_prefill`。若不满足，先复制行号再走原路径。
- 传入 `int(idx_mapping_np[0])` 并设置 `do_not_specialize=["row"]`。
  [JIT 绑定](https://github.com/triton-lang/triton-ascend/blob/89e4bfea95e050244baa9240811e497c7df1461b/python/triton/runtime/jit.py#L401-L421)关闭值特化后，
  [C++ 参数处理](https://github.com/triton-lang/triton-ascend/blob/89e4bfea95e050244baa9240811e497c7df1461b/python/src/specialize.cc#L229-L248)不会把 1 折成常量或给 0 增加对齐特化。
  行号 0–3 可用运行时 i32，写映射时扩展至 i64。直接用标量寻址，
  不从尚未写入的设备映射加载。其余设备位置、提示和采样值仍按原逻辑读取。
- [R-SWA 的可选索引及批次构造](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/model_runner.py#L1308-L1323)
  在单行提交之后。保持同流顺序，[块表和槽位映射](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/gpu/model_runner.py#L1784-L1804)
  可立即使用新行号。跨流消费者必须继承原有依赖。

验收须覆盖行号 0、1 和普通非零行之间的切换，核对同一编译签名、旧批次未变、
本步块表与槽位、位置、采样反馈和物理状态。核对单行准备不再复制映射，
预填充仍保留复制。CPU 回放无法证明设备图重放或端到端时延。
