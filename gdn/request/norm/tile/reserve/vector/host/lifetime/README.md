# A2 纯向量门控归一化的 TPipe 生命周期

## 入口、交接与最小验收

[GitHub 双架构工作流](../../../../../../../../.github/workflows/gdn-vector-lifetime.yml)
运行 `python -u gdn/request/norm/tile/reserve/vector/host/lifetime/check_lifetime.py results`。
从[已验证的主机入口](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52676956890)
接收两份[生成源码](../evidence/generated/)、同架构编译记录与原始消费者回执。
在固定版代码上先应用[主机补丁](../host.patch)，核对完整生成器和注册单元摘要，
再应用[生命周期补丁](lifetime.patch)。编译两个 C++ 翻译单元，接入 wheel 的真实 TVM
目标入口，生成 64 行预填充和 1 行解码。仅原有精确白名单的纯 AIV 路径生效。

- 混合模式和只改变 epsilon 的白名单拒绝样例须逐字节复现。纯 AIV 只允许删除四个未使用的
  Cube 缓冲对象及其初始化、移动一次资源释放、替换两对事件编号的获取和释放方式。
- 完整核体逐字节核对允许的增量。保持 58,304 B 的唯一 VECCALC 分配、全部 14 个视图、
  读写地址、FP32 运算、BF16 写回及流水屏障。事件种类及相对数据操作的位置不能变化。
  输出写回之后才可释放 TPipe。主机部分、四指针及当前流、128/2 个逻辑块不变。
- 复用旧请求的反馈和投影证据，不再运行同一 CPU 业务或计时。新摘要补丁以
  [原始绑定器](../../consumer/binding.py)为基线。两端都成功、生成单元和绑定补丁一致时才可交付。

## SDK 依据与事件判断

[上游生成器](https://github.com/tile-ai/tilelang-ascend/blob/89a9364e47a341fffdd65ed94786b1d4f9b6a78c/src/target/codegen_ascend.cc#L1018-L1043)
在前置代码末尾调用 `Destroy`。实际[纯向量单元](../evidence/generated/prefill.cc#L20-L44)
随后才取 UB 视图。华为将 [Destroy](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0112.html)
定义为释放资源。[GetWithOffset](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0164.html)
从已初始化的缓冲区取视图，文档未保证释放后仍可使用。将资源管理覆盖全部访问。
[A2、B2、A1、CO1](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/programug/Ascendcopdevg/docs/en/guide/programming_guide/programming_model/ai_core_simd_programming/tpipe_tque_programming/tpipe_tque_paradigm.md)
对应 L0A、L0B、L1、L0C，两份向量核没有引用这些对象。去掉四次初始化不折算为 UB 节省。

保留 TPipe 时，[SetFlag/WaitFlag 的约束](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/ascendcopapi/atlasascendc_api_07_0270.html)
要求从框架取得编号。现有 MTE2_V 和 V_MTE3 各有一对相邻的 Set/Wait，都在同一
AIV 分支内，无跨迭代引用。分别在 Set 前用 `pipe.AllocEventID` 取得本类编号，
成对使用，Wait 后立即按[同一类型释放](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta3/API/ascendcopapi/atlasascendc_api_07_0115.html)。
任一时刻仅有一对待完成，不依赖两个编号是否不同，也不再写死 1 和 2。
此证明限于生成源码。目标 CANN 编译、事件资源、实际异步搬运和设备结果仍需验证。

## 应用与撤回

先按[上一阶段](../README.md#交付与回退)安装后端至 `host.patch`，然后从此目录执行
`git -C "$TL" apply --check --whitespace=error "$PWD/lifetime.patch"`，
再用同一命令去掉 `--check` 实际应用。沿用两个显式属性和既有生成头。
重建生成器和注册单元，清理编译缓存并重启。实验仅将注册名改为私有名称以加载临时插件。

在两份 `gdn-vector-lifetime-<架构>` 产物中确认 `lifetime.json` 的 `stage` 为
`verified`，核对同一长度的 `sha256`、`body_sha256`、`operations_sha256` 和绑定摘要。
`operations_sha256` 覆盖任务索引起至最后一条输出搬运的源码，仅剔除已独立按完整文本核准的
两对事件语句。原请求回执只证明旧核体数据操作的 CPU 结果，不验证新事件的设备行为。

在 vLLM-Ascend 侧使用[原消费者安装步骤](../../consumer/README.md#安装与撤回)。
若已安装上轮 `binding.patch`，须先撤回上轮绑定补丁。然后从本轮产物目录执行
`git -C "$ASC" apply --whitespace=error "$PWD/binding.patch"`。
本轮只改绑定器中的两个源码摘要和说明。使用新源文件分别构建设备库并更新可信构建记录。
切换前须完成目标设备验收，当前仍默认关闭。

回退时先停用并排空任务，从本轮产物目录反向应用绑定补丁，从本目录反向应用
`lifetime.patch`。恢复上一阶段的配套绑定和设备库，重建后端并重启。
原 [Tile-AI MIT 声明](../../../../../../../LICENSE.tilelang) 和
[仓库许可范围](../../../../../../../../LICENSE-SCOPE.md) 保持有效。

## 生成器验收

[GitHub 52680917964](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52680917964)
的 [Arm](evidence/aarch64/lifetime.json) 和 [x86](evidence/x86_64/lifetime.json)
通过。两端的 [64 行](evidence/generated/prefill.cc) 和 [1 行](evidence/generated/decode.cc)
导出单元逐字节一致。生成器在最后一次写回语句之后释放 TPipe，保留 14 个 UB 视图，
两对事件均按类型申请和释放，数据操作与之前使用的计算内核相同。绑定器使用
[最终摘要补丁](evidence/generated/binding.patch)。设备事件语义和异步写回仍须独立验证。
