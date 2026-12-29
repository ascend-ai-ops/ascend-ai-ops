[GitHub 52474700563，Arm 作业](https://github.com/ascend-ai-ops/ascend-ai-ops/actions/runs/52474700563/job/162334513323)
在第一层 BF16 投影后的激活核对处停止。直接 CPU F.linear 与 FP32 累加再转 BF16 的参考
有 5283/9216 个不同元素，最大绝对误差为 0.001953125。没有得到这组 CPU 库的性能对比。
后续专门核对投影、激活和下游输出，保留首轮结果。
