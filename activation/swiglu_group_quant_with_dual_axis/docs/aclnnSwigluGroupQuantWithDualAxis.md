# aclnnSwigluGroupQuantWithDualAxis

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
<!-- end id1 -->

## 功能说明

融合Clipped-SwiGLU、可选weight以及最后一维/行方向两路MX FP8量化。`groupIndexOptional`使用cumsum语义；
`weightOptional`仅允许在group场景使用。详细公式和输出Shape见[算子README](../README.md)。

## 接口原型

```cpp
aclnnStatus aclnnSwigluGroupQuantWithDualAxisGetWorkspaceSize(
    const aclTensor *x, const aclTensor *weightOptional,
    const aclTensor *groupIndexOptional, int64_t dstType,
    int64_t quantMode, double clampLimit, bool outputOrigin,
    double alpha, double bias, const aclTensor *y1Out,
    const aclTensor *mxScale1Out, const aclTensor *y2Out,
    const aclTensor *mxScale2Out, const aclTensor *yOriginOut,
    uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnSwigluGroupQuantWithDualAxis(
    void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, aclrtStream stream);
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| x | 输入 | 二维`[T,2H]`，FLOAT16或BFLOAT16。 |
| weightOptional | 可选输入 | group场景逐行weight，T个元素，支持FLOAT16/BFLOAT16/FLOAT32。 |
| groupIndexOptional | 可选输入 | INT64一维cumsum边界；不传表示non-group。 |
| dstType | 属性 | 35为FLOAT8_E5M2，36为FLOAT8_E4M3FN，默认36。 |
| quantMode | 属性 | 仅支持1。 |
| clampLimit | 属性 | `-1.0`关闭Clamp，否则为有限正数。 |
| outputOrigin | 属性 | 是否输出乘weight前激活。 |
| alpha | 属性 | 有限正数，默认1.0。 |
| bias | 属性 | 有限数，默认0.0。 |
| y1Out/y2Out | 输出 | `[T,H]`，dtype由dstType指定。 |
| mxScale1Out | 输出 | `[T,ceil(ceil(H/32)/2),2]`，FLOAT8_E8M0。 |
| mxScale2Out | 输出 | group为`[floor(T/64)+G,H,2]`；non-group为`[ceil(T/64),H,2]`。 |
| yOriginOut | 输出 | outputOrigin为true时`[T,H]`且dtype与x一致，否则为空Tensor。 |

## 约束说明

- x非空、仅二维，`2H>=64`且能被64整除。
- groupIndex非空、非负、非递减，末元素必须等于T；重复端点表示空组，允许存在。
- groupIndex的元素值在设备执行时校验。非法值触发设备执行异常，异步调用可能在后续流同步时才报告失败；失败后所有输出均不可使用。GetWorkspaceSize阶段只校验元数据，不保证元素值合法。
- non-group场景禁止传weight。
- 仅前向，默认支持确定性计算。

## 调用说明

先调用第一段接口获取workspace和executor，再调用第二段接口执行。完整代码参见
[`test_aclnn_swiglu_group_quant_with_dual_axis.cpp`](../examples/test_aclnn_swiglu_group_quant_with_dual_axis.cpp)。
