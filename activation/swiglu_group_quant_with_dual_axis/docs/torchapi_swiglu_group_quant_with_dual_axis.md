# swiglu_group_quant_with_dual_axis

## 产品支持情况

仅支持Ascend 950PR/Ascend 950DT。

## 功能说明

融合Clipped-SwiGLU、可选weight与两个方向的MX FP8量化。第一路与`swiglu_group_quant(..., quant_mode=5)`
保持字节级一致；第二路按group cumsum边界沿行方向量化。

## 函数原型

```python
cann_ops_nn.swiglu_group_quant_with_dual_axis(
    x, weight=None, group_index=None, *, dst_type=292,
    quant_mode=1, clamp_limit=-1.0, output_origin=False,
    alpha=1.0, bias=0.0
) -> (y1, mx_scale1, y2, mx_scale2, y_origin)
```

## 参数说明

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| x | Tensor | 二维`[T,2H]`，torch.float16或torch.bfloat16，NPU Tensor。 |
| weight | Tensor，可选 | 仅group场景支持，T个元素，dtype为float16/bfloat16/float32。 |
| group_index | Tensor，可选 | INT64一维非空cumsum边界；元素非负、非递减，末项等于T，重复端点允许；不传表示non-group。 |
| dst_type | int | 291为float8_e5m2，292为float8_e4m3fn。 |
| quant_mode | int | 仅支持1。 |
| clamp_limit | float | `-1.0`关闭Clamp，否则为有限正数。 |
| output_origin | bool | 是否返回乘weight前激活。 |
| alpha | float | Sigmoid缩放，有限正数。 |
| bias | float | 第二分支偏置，有限数。 |

输出Shape见[算子README](../README.md)。算子仅前向，不支持autograd；支持eager和TorchAir图模式。

## 调用示例

```python
import torch
import torch_npu
import cann_ops_nn

x = torch.randn((128, 768), dtype=torch.bfloat16, device="npu")
group_index = torch.tensor([32, 64, 96, 128], dtype=torch.int64, device="npu")
y1, s1, y2, s2, origin = cann_ops_nn.swiglu_group_quant_with_dual_axis(
    x, group_index=group_index, dst_type=292, clamp_limit=7.0,
    output_origin=True, alpha=1.702, bias=1.0)
```

`group_index` 的元素值在设备执行时校验，不拷回主机同步检查。非法值会触发设备执行异常，可能在后续 `torch.npu.synchronize()` 时才报告；失败后所有输出均不可使用。
