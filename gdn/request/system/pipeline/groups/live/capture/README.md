# 核对捕获时的状态视图能否跨页复用

GitHub 工作流 `gdn-capture-inputs.yml` 从 capture.py 进入，继承四表单行整理和迁移。
前一次只验证了运行时新返回的元数据。本次在首个真实步前，先用一个合成的单行解码描述，
在同一套构建器上调用 `prepare_attn(for_capture=True)`，使用固定上游的
`build_for_cudagraph_capture`。暂存这一次构建得到的 24 份层映射。
随后沿运行时路径更新已有地址，用捕获阶段返回的描述符实际驱动各组首层的卷积和递推。

最低要求是三组捕获时先看到零页，随后在不替换捕获视图的条件下读到各自的 3、5、7 和
11、13、17。查询、长度、卷积和递推入口的 24 组地址都须与当前运行路径一致。读出和
写回页必须与已验收的跨页回执相符。这里只运行捕获前的元数据构建，不调用设备图 API。

## 验收结果

[GitHub 52686313340](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52686313340)
在 [Arm](evidence/aarch64/capture.json) 和 [x86](evidence/x86_64/capture.json) 均通过。
每步 24 层各比对四个视图的地址、形状与步长，合计 96 次检查。组内多个层共享视图，
96 不是独立缓冲区个数。三个组的物理页依次从零页变为 3、5、7，再变为 11、13、17。
查询边界和长度保持 `[0, 1]`。六次使用原描述符计算的卷积、递推和写回页均匹配上轮回执。

捕获准备由[插件的元数据选择](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/attn_utils.py#L529-L541)
进入[上游 GDN 方法](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/attention/backends/gdn_attn.py#L1014-L1037)。
该方法不传运行时请求数，因此捕获阶段保留原填充逻辑。随后三组核直接写入这一组常驻目的地址。
这里的合成捕获行来自单项解码元数据，未启动完整捕获调度器或验证设备异步可见性。
