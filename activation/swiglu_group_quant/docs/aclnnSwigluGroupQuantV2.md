# aclnnSwigluGroupQuantV2

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR/Ascend 950DT</term>：支持
<!-- end id1 -->

## 功能说明

在一次调用中完成带可选Clamp的SwiGLU、可选逐行weight乘法以及最后一维MX FP8量化。该接口是
`aclnnSwigluGroupQuant`的V2接口，增加`alpha`和`bias`参数；仅用于`quantMode=5`，不改变旧接口行为。

设输入`x=[A,B]`，则量化前激活为：

$$F=clamp_{max}(A,limit)\times sigmoid(alpha\times clamp_{max}(A,limit))\times
(clamp(B,-limit,limit)+bias)$$

若提供`weightOptional`，量化输入为`cast(F\times weightOptional, x.dtype)`；`yOriginOut`始终表示乘weight前的`F`。

## 接口原型

```cpp
aclnnStatus aclnnSwigluGroupQuantV2GetWorkspaceSize(
    const aclTensor *x, const aclTensor *weightOptional,
    const aclTensor *groupIndexOptional, const aclTensor *scaleOptional,
    int64_t dstType, int64_t quantMode, int64_t blockSize,
    bool roundScale, double clampLimit, double dstTypeMax,
    bool outputOrigin, double alpha, double bias,
    const aclTensor *yOut, const aclTensor *yScaleOut,
    const aclTensor *yOriginOut, uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnSwigluGroupQuantV2(
    void *workspace, uint64_t workspaceSize,
    aclOpExecutor *executor, aclrtStream stream);
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| x | 输入 | 二维`[T,2H]`，FLOAT16或BFLOAT16；`2H>=64`且能被64整除。 |
| weightOptional | 可选输入 | 逐行weight，元素数为T，支持FLOAT16、BFLOAT16、FLOAT32。 |
| groupIndexOptional | 可选输入 | mode 5不支持，必须传`nullptr`。 |
| scaleOptional | 可选输入 | mode 5不支持，必须传`nullptr`。 |
| dstType | 属性 | 35为FLOAT8_E5M2，36为FLOAT8_E4M3FN。 |
| quantMode | 属性 | 仅支持5。 |
| blockSize | 属性 | 支持0或32。 |
| roundScale | 属性 | 必须为true。 |
| clampLimit | 属性 | `-1.0`关闭Clamp，否则必须为有限正数。 |
| dstTypeMax | 属性 | 保留参数，默认15.0。 |
| outputOrigin | 属性 | 是否输出乘weight前的激活。 |
| alpha | 属性 | Sigmoid输入缩放，有限正数，默认1.0。 |
| bias | 属性 | 第二分支偏置，有限数，默认0.0。 |
| yOut | 输出 | `[T,H]`，dtype由dstType指定。 |
| yScaleOut | 输出 | `[T,ceil(ceil(H/32)/2),2]`，FLOAT8_E8M0。 |
| yOriginOut | 输出 | outputOrigin为true时为`[T,H]`且dtype与x一致，否则为空Tensor。 |

## 约束说明

- 仅支持二维非空输入，不支持group和外部scale。
- 量化使用32元素MX block，scale按两个一组存放；未使用的padding位置填0。
- 支持非连续x和weight，接口内部转为连续存储。
- 默认支持确定性计算。

## 调用说明

先调用`aclnnSwigluGroupQuantV2GetWorkspaceSize`获取workspace和executor，再调用
`aclnnSwigluGroupQuantV2`执行。完整代码参见
[`test_aclnn_swiglu_group_quant_v2.cpp`](../examples/test_aclnn_swiglu_group_quant_v2.cpp)。
