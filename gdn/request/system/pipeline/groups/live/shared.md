# 共享底层存储的换页边界

## 现有回执证明到哪一步

[捕获输入](capture/README.md)验证了 24 层逐层持有的四种视图。实际执行迁移及卷积、递推的
是三个组各自的首层。[分配器替身](../../../ring/abi/graph/aligned/groups/consume/consume.py)
为三组分别分配了独立字节区。因此目前确认的是页表寻址和状态更新。即使三组各自都能正确换页，
仍有必要检查不同组在同一物理槽内有没有互相覆盖的读写区间。

## 底层地址推导

固定[等页规划](../../../ring/abi/graph/aligned/groups/plan.md)下，
[vLLM 分配规划](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/core/kv_cache_planning.py#L530-L575)
在每组开始时将描述符的字节偏移重新置零。层在外、块在内的等页模式允许不同组的
同序层共用存储。Ascend [统一分配器](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/attn_utils.py#L1520-L1542)
从一个底层张量生成[逐层切片](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/attn_utils.py#L1365-L1407)。
Qwen3.5 在[候选模型列表](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/attn_utils.py#L1582-L1617)
中。还需满足张量布局、后端与跨组组件平面的条件。不能仅凭模型名断言采用此路径。

设物理页距 P 为 2,146,304 B，每层有 B 个块，层距为 B×P，组内序号 j 从零开始。
给定一组实际物理页号 p，该页起始字节为 `base + j × B × P + p × P`。
其前 49,152 字节属于卷积历史，余下 2,097,152 字节属于 FP32 状态。
两个组可以有相同的起始指针，但若要并发写不同内容，同序层的活跃页号必须不同。
以 43 个块覆盖夹具最大页号 42，八个序号的总底层容量为 738,328,576 B。
这是假定无附加间隔时的布局推导，不代表线上缓存配置。

[描述符填充](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/mamba_utils.py#L965-L1005)
按组、层、状态依次写指针，[网格](https://github.com/vllm-project/vllm/blob/82b186332050086d6d5abc711168eef352d83d9a/vllm/v1/worker/mamba_utils.py#L1184-L1207)
以状态总数为第二维。当前观察器按 `state // 2` 取组，只适用于每组一层。
扩至 24 层要读实际的 `state_group_indices`。每组有 16 个状态描述符，单片时网格为
`(1, 48, 1)`。若全部 24 层各迁移一页且无 ReplaySSM 跳过，单向逻辑字节数为
51,511,296 B，即 49.125 MiB。现有实测的 6,438,912 B 只对应三层。不能把条件推导当作带宽实测。

## 下一次联通的最低验收

先取得真实规划器的描述符和 Ascend 返回的组件视图。只在这些视图确认共享时执行下列判断。

1. 用位置 127 保留源页 3、5、7，位置 128 切换到 11、13、17。全注意力组的 41、42 两页填入独立哨兵。
2. 提交前从实际地址枚举读写区间。所有目标写区间须两两分离，不能覆盖任何仍需读取的别组源页。
   不能仅以三个张量对象或基址是否不同作判据。若出现冲突，停止本次候选并追查块分配和复用时序。
3. 对整体底层存储检查一次全部目标区间的并集。只允许这 24 个目标页变化，旧页、全注意力哨兵和其他块均不变。
   原先每个独立张量中只允许一页变化的断言不适用于共享视图。
4. 用先前捕获的描述符读取三个首层，复用既有卷积、递推和整页摘要。其余 21 层逐页核对来源和内容。
   这一步不需要重复归一化和投影计时，也无需 NPU。
