# SwigluGroupQuantWithDualAxis

## 功能说明

该算子融合Clipped-SwiGLU、可选逐行weight乘法以及两个方向的MX FP8量化，一次输出：

- `y1`、`mxScale1`：沿最后一维量化；数值规则与`SwigluGroupQuant`的`quantMode=5`一致。
- `y2`、`mxScale2`：group场景按`groupIndex`边界沿行方向量化；非group场景按全体行量化。
- `yOrigin`：可选的乘weight前激活结果。

激活公式为：

$$F=clamp_{max}(A,limit)\times sigmoid(alpha\times clamp_{max}(A,limit))\times
(clamp(B,-limit,limit)+bias)$$

若提供weight，两个量化分支的输入均为`cast(F*weight, x.dtype)`。

## 接口

- ACLNN：[`aclnnSwigluGroupQuantWithDualAxis`](docs/aclnnSwigluGroupQuantWithDualAxis.md)
- Torch：[`swiglu_group_quant_with_dual_axis`](docs/torchapi_swiglu_group_quant_with_dual_axis.md)

## 规格约束

- `x`仅支持二维`[T,2H]`、FLOAT16或BFLOAT16，非空，`2H>=64`且能被64整除。
- `quantMode`仅支持1；`dstType`支持FLOAT8_E4M3FN和FLOAT8_E5M2。
- `groupIndex`可选，必须为非空INT64一维cumsum边界：非负、非递减、末元素等于T。
- `weight`仅在group场景支持，元素数为T，dtype支持FLOAT16、BFLOAT16、FLOAT32。
- non-group场景禁止weight。
- `clampLimit=-1.0`关闭Clamp，否则必须为有限正数；`alpha`必须为有限正数，`bias`必须有限。
- 仅前向，不支持反向传播。

## 输出Shape

| 输出 | Shape | dtype |
| --- | --- | --- |
| y1 | `[T,H]` | dstType |
| mxScale1 | `[T,ceil(ceil(H/32)/2),2]` | FLOAT8_E8M0 |
| y2 | `[T,H]` | dstType |
| mxScale2（group） | `[floor(T/64)+G,H,2]` | FLOAT8_E8M0 |
| mxScale2（non-group） | `[ceil(T/64),H,2]` | FLOAT8_E8M0 |
| yOrigin | outputOrigin为true时`[T,H]`，否则空Tensor | 与x一致 |

## 调用示例

- ACLNN示例：[`test_aclnn_swiglu_group_quant_with_dual_axis.cpp`](examples/test_aclnn_swiglu_group_quant_with_dual_axis.cpp)
- Torch示例见Torch API文档。

## 产品支持

仅支持Ascend 950PR/Ascend 950DT。
