# 每次同步后读取四个 UB 系数

## 入口与验收

从 [单写历史页](../README.md) 已归档的
[AscendC](../generated/candidate.cc#L103-L130) 和 [TIR](../generated/candidate.tir#L80-L90)
出发。按原工作流安装对应架构的 TileLang 0.1.4 发行包，执行
`python gdn/history/coeff/emit_coeff.py results`。脚本核对归档哈希，按顺序应用
[history.patch](../history.patch) 和 [coeff.patch](coeff.patch)，再用
[原生成入口](../emit.py) 处理调用方的实际参数。输出 `candidate.cc`、
`candidate.tir` 和 `coeff.json`，供同机 C++ 回放与单写版对照。未叠加首块跳过。

只接受以下结果。

- 生成的每组代码保留一个位于首个读取之前的 `PIPE_ALL`。读取四个独立 FP32 系数，
  再按原顺序分别乘以 K 的四行，每行 128 项。检查真实生成代码里的系数下标、
  行偏移、UB 存储范围及循环外代码。保留全部 DMA、跨核事件和后续同步。
- 两个头，每头两个向量子核，每个子核八块，每块十六组。预期该段屏障从每组四个
  减至一个，按循环展开计从 2048 减至 512。若编译器重新插入屏障、提前读系数、
  改动工作区或改变控制流，拒绝候选。以 `coeff.json` 的实测生成结果为准。
- 后续消费端在每个架构同一进程检查历史页 S、更新的 V、最终状态 FS 与读出。
  CPU 回放不能验证设备异步时序。实际 NPU 还需核对同步正确性、标量寄存器压力、
  指令等待和总时延。屏障数不代表耗时。

## 改动依据

[固定示例](https://github.com/tile-ai/tilelang-ascend/blob/d1c87a487f6075b1299dcbc7c4864b23ef76630e/examples/linear_attention_and_rnn/opt_gdn/opt_gdn_chunk_h.py#L103-L120)
先用向量指数写满 64 个系数，四行乘法之间没有系数写入。归档 A2 代码的 K 与系数
使用互不重叠的 UB。每组开头的全管线屏障保留生产者到标量读的依赖。
组内先把四个系数绑定到局部标量，利用
[标量实参分支](https://github.com/tile-ai/tilelang-ascend/blob/d1c87a487f6075b1299dcbc7c4864b23ef76630e/tilelang/language/ascend_tile.py#L1104-L1117)
避开[发行版逐次插入屏障的路径](https://github.com/tile-ai/tilelang-ascend/blob/TileLang-ascend-v0.1.2.000-release/src/target/codegen_ascend.cc#L1798-L1818)。
固定提交的 [C++ 生成器](https://github.com/tile-ai/tilelang-ascend/blob/d1c87a487f6075b1299dcbc7c4864b23ef76630e/src/target/codegen_ascend.cc#L3260-L3287)
也区分指针和标量实参，但向量掩码接口已变化。发行包生成结果只覆盖对应版本。

补丁只作用于启用单写的 FP16、FP32 累加、两头 1024-token 示例和固定分块。
它不改变单请求解码的 GM 写回。保留 [Tile-AI MIT 许可](../../LICENSE.tilelang)。
