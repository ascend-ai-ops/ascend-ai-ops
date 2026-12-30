# 固定 Qwen3.5-4B 的常规等页缓存分组

## 入口、交接与验收

三组验收器调用 `plan.plan()`。从[固定版本的公开模型配置](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json)
取文本层次序和头部形状，只读 config.json，不加载权重。按普通单卡解码条件构建 32 个层的缓存规格。
交给[固定版本 vLLM 的 get_kv_cache_groups](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/core/kv_cache_planning.py#L924-L984)，
再用[上游 Mamba 枚举函数](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/mamba_utils.py#L657-L700)取实际组号。
输出可写入 JSON 的字典。`groups` 的数组下标是全局缓存组号，每项含 `kind` 与 `layers`。
`gdn_ids` 按全局组号升序排列。按其顺序枚举得到对齐张量的第一维下标。

最小验收要求全部 32 个文本层各出现一次，三个 GDN 组和一个全注意力组各八层，
三个 GDN 组有相同的可复用规格和一个状态槽。组编号和层顺序直接取规划器输出。
后续测试应通过每组实际层名查找元数据，核对主组与跟随组各自的页号、卷积和递推地址。
这里没有初始化模型、分配 KV 缓存或执行设备图。

## 固定来源与设定

[plan.py](plan.py) 在读取每个文件后按 Git blob 摘要核验原始字节。模型固定为
`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`，配置 blob 为
`557d961b205319c6a7da5f757f565b69b3967b7d`，文本层按三层 linear、一层 full 重复八次。
只对公开固定地址做 GET，无鉴权和重定向。上游源码沿用 [Apache 2.0 声明](../../../../../../../LICENSE.vllm)。

- 按[模型加载器的空前缀](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/model_loader/utils.py#L82-L110)，
  [条件生成模型](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/models/qwen3_5.py#L531-L534)
  和[文本模型](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/models/qwen3_5.py#L353-L355)
  组成前缀 `language_model.model`。[逐层加载](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/models/qwen3_5.py#L256-L265)
  时[线性层与全注意力分流](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/models/qwen3_5.py#L144-L161)。
  [GDN 直接注册](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L1205-L1208)
  为 `.linear_attn`，[全注意力内部](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/model_executor/models/qwen3_next.py#L372-L381)
  追加 `.attn`。用配置顺序模拟[注册顺序](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/config/vllm.py#L4475-L4483)。
- 假定单卡文本解码、无草稿、无内部检查点、开启前缀缓存、每块 128 个 token、无特殊量化或稀疏布局。
  沿[插件普通分支](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/core/kv_cache_config_builder.py#L285-L320)
  从通用规划器进入。直接提供逐层规格及非 block-outermost 布局，跳过模型实例构造、插件布局选择和设备探测。
  后端枚举只作标签，dtype 大小由 PyTorch 给出。按配置构造 BF16 的卷积缓存与 FP32 的递推缓存。
  每层 GDN 页为 2,146,304 字节，BF16 的 K/V 页为 524,288 字节。
  [页大小统一逻辑](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/core/kv_cache_planning.py#L240-L282)
  负责为较小的 K/V 页补齐空间。返回的 `page_bytes` 只描述此次设定下统一后的单层页。
- 在原版参数类、管理器共享判断和缓存组对象上运行[按管理策略分桶](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/core/kv_cache_planning.py#L143-L167)
  与[等页分组](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/core/kv_cache_planning.py#L389-L429)。
  预期前三组依次覆盖层号模 4 为 0、1、2 的 GDN 层，最后一组覆盖余数为 3 的全注意力层。
  若部署选中[混合页的 block-outermost 分支](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/core/kv_cache_planning.py#L757-L877)，
  状态组数由每块能容纳的状态数量决定，应读取实际分组后再判定是否适用。
