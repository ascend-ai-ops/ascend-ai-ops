# 物理页距影响 UPDATE 的命中

**先保留 events。暂停将当前 rows 和 tile 作为 V2 混合页的上机候选。**
两档的 CPU 证据仍适用于独立的三行紧凑状态。下列判断是固定提交的源码推导，
尚未测量 CANN 选择器收到的实际张量。

## 从分配器跟到内核

1. [补丁安装](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/patch/worker/__init__.py#L56)后，
   [V2 实际分配与绑定入口](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/patch/worker/patch_attn_utils.py#L88-L98)
   由插件替换。[分配分流](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/attn_utils.py#L1598-L1665)同时取决于模型、布局和缓存组。
   在 MambaSpec 直接描述两个状态的路径，
   [统一分配](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/attn_utils.py#L1401-L1406)把各状态按其形状和数据类型交给
   [物理槽视图](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/attn_utils.py#L1435-L1451)，使用描述符的 block_stride。
   [另一条路径](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/attn_utils.py#L1842-L1859)调用
   [Mamba 重排](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/attn_utils.py#L1679-L1696)，使用填充后的页大小或原始页大小。
2. 这两条路径的[共用函数](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/worker/v2/attn_utils.py#L1224-L1259)逐个安放组件，
   验证它们都能放进物理槽，保留整个槽的字节距离作为相邻块的间隔。
   [GDN](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L802-L803)取第 1 个组件作递推状态，
   [UPDATE](https://github.com/vllm-project/vllm-ascend/blob/5275f4bf77327d27259ec55a613039cce1b95772/vllm_ascend/attention/gdn.py#L986-L1001)把第 0 个组件传给卷积。
   当它们在同一槽内，BF16 卷积视图为 `[B, 3, 8192]`，
   其元素步长是 `(物理槽字节数 / 2, 8192, 1)`。卷积自身占 49152 B。
   只要还存放非空的第二组件，即使完全没有页尾填充，第一维步长也大于 24576。
3. [FLA 主机](https://github.com/flashserve/flash-linear-attention-npu/blob/56d1c7cbdb2813baad733545493803deb24afeca/fla/ops/ascendc/gdn/gdn_preprocess/causal_conv1d/op_host/causal_conv1d_tiling_validation.h#L434-L450)在有三维 stride 时将前两维写入 tiling，
   要求最后一维为 1。若无该元数据则推导紧凑步长。
   传入原始视图步长时，[rows](rows/rows.patch)和 [tile](rows/tile/tile.patch)
   的等值条件均不成立。[events](ring.patch)没有这一限制。
   设备前端是否先重排、是否回写原页仍需独立确认。仅凭 tiling 显示 24576
   不能证明缓存本身紧凑，也不能排除额外复制。

## 共享槽的 CPU 验收

[双架构验收已完成](rows/tile/hybrid/README.md)。新增 hybrid 独立选择器，
保持前三档条件不变。实验把实际分配的视图步长交给 CPU 模型，仍需核实稳定 ABI 到
CANN 的调用是否保留该步长。

从相同版本的 `create_cache_component_views` 建立共享字节槽，把相同的单请求
64 行预填充和 15 步解码反馈交给同机原版与候选。先按原版选择器的源码条件确认回退，
再只放宽两个选择器的页间距。保留行内连续、地址对齐、有符号地址计算不溢出和
任务形状限制。每次仍按实际页距定位页首。多行搬运只跨页内的三行。
在视图入口和主机 tiling 边界记录形状、类型、步长与分块，不记录客户输入。

每步对比选中页的历史与输出、反馈、未选页、递推区域及页尾。只在卷积调用前后
检查同页递推区域未被触碰，后续递推仍应正常写入。候选必须实际进入两个分支，
并复现各项调用与缓冲申请计数。拒绝通过复制紧凑临时页来满足判断。
[交接包](delivery/README.md)已为混合页增加第四档。
