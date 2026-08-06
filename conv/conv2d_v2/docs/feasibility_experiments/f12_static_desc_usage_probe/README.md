# F-12：静态 TensorDesc 实际使用位置探针

## 目的

只验证 DIFF-D-012 的“按使用位置拆分”问题，不调用生产 BiasAdd-Conv Pass：

- 静态 x、filter、output 的目标 Conv 基线；
- x 的 batch 维未知且 output 同样未知；
- x 的空间维未知而 output 保持静态。
- Pattern 对动态 x 的最小匹配行为（只统计是否进入 `MeetRequirements`）。

探针只构造带 bias 的 Conv2D Replacement，并像生产 Replacement 一样，直接使用各边界
TensorDesc 的 shape 调用 `InferShape`，不以具体运行时 shape 替换未知维度。

## 隔离边界

源码和脚本位于 `docs/feasibility_experiments/`，编译产物只写入 `/tmp`，不进入 CMake、
生产 Pass 或正式 UT。

## 结果解释

`built=true` 且 `inferStatus=SUCCESS` 只能证明该描述组合在目标 Conv 构造和推导层面可用；
它不自动改变旧 Pass 的融合白名单。最终是否放宽当前检查，仍需与旧 `.cc` 对应分支逐项核对。

本次运行结果：

```text
static: built=true, inferStatus=0, outputShape=[1,8,8,8]
dynamicBatchXAndOutput: built=true, inferStatus=0, outputShape=[-1,8,8,8]
dynamicSpatialX: built=true, inferStatus=0, outputShape=[1,8,8,8]
dynamicFilter: built=true, inferStatus=0, outputShape=[1,8,8,8]
dynamicBias: built=true, inferStatus=0, outputShape=[1,8,8,8]
dynamicOffset: built=true, inferStatus=0, outputShape=[1,8,8,8]
dynamicRReshapeOutput: built=true, inferStatus=0, outputShape=[-1,4,8,8,8]
dynamicInputPattern: sourceBuilt=true, status=1343225857, meetCount=1
```

`dynamicInputPattern` 的 `meetCount=1` 表明 Pattern 可以匹配动态 x；状态为
`GRAPH_FAILED` 是因为该隔离 Pass 的 `Replacement` 故意返回空图，只用于统计匹配，不能解释为
目标图构造失败。正式 Pass 仍要求 Conv 输出描述可读、非空，因为旧 Pass 的常量 bias Cout
判断和目标图描述恢复都依赖该描述；动态边界输入（x/filter/offset，以及 Variable bias）不再
被一个统一的“所有维度必须静态”门槛提前拒绝，但 C/R/P 各自的旧 shape 规则仍保留。
