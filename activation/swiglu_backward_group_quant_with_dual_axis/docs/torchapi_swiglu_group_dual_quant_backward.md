# swiglu_group_dual_quant_backward

[📄 查看源码](https://gitcode.com/cann/ops-nn/tree/master/activation/swiglu_backward_group_quant_with_dual_axis)

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&Ascend 950DT系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：不支持
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

swiglu_group_dual_quant_backward是融合算子的Torch接口，完成带可选Clamp和weight的SwiGLU反向计算及双轴MX量化。底层封装aclnnSwigluGroupQuantBackward。

- 非group场景：不传入group_index和weight，返回4个Tensor：
  (y1, scale1, y2, scale2)。
- group场景：传入group_index，可选传入weight和y_origin；传入weight时返回5个Tensor：
  (y1, scale1, y2, scale2, grad_weight)。
- group_index采用cumsum模式，表示每个分组的累计行终点，不是每组的行数。
- 当前只支持二维输入，x shape为[T, 2H]，grad_y shape为[T, H]，且x尾轴满足64元素对齐。

## 函数原型

```python
swiglu_group_dual_quant_backward(
    grad_y,
    x,
    *,
    weight=None,
    y_origin=None,
    group_index=None,
    clamp_limit=-1.0,
    alpha=1.0,
    bias=0.0,
    quant_mode=1,
    dst_type=36,
) -> List[torch.Tensor]
```

## 参数说明

| 参数名 | 参数类型 | 可选/必选 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- | --- |
|grad_y| Tensor | 必选 | SwiGLU输出的反向梯度。 |torch.float16、torch.bfloat16| [T, H]，与x尾轴一半对应 |
|x| Tensor | 必选 | SwiGLU前向输入。 |torch.float16、torch.bfloat16| [T, 2H]，尾轴为64的整数倍 |
|weight| Tensor | 可选 | 每个token的weight，用于加权grad_y。 |torch.float16、torch.bfloat16、torch.float32| [T] |
|y_origin| Tensor | 可选 | 前向SwiGLU的原始输出，用于计算grad_weight。 |torch.float16、torch.bfloat16| [T, H]，与grad_y一致 |
|group_index| Tensor | 可选 | 分组累计终点。 |torch.int64| [G]，严格递增且最后一个值为T |
|clamp_limit| float | 可选 | Clamp阈值，默认-1.0表示不启用Clamp。 | - | - |
|alpha| float | 可选 | SwiGLU变体的alpha系数，默认1.0。 | - | - |
|bias| float | 可选 | SwiGLU变体的bias系数，默认0.0。 | - | - |
|quant_mode| int | 可选 | 量化模式，当前仅支持1。 | - | - |
|dst_type| int | 可选 | 输出FP8类型，35为E5M2，36为E4M3FN。 | - | - |

## 返回值说明

| 参数名 | 参数类型 | 描述 | 数据类型 | 维度(shape) |
| --- | --- | --- | --- | --- |
|y1| Tensor | -1轴MX量化结果。 | torch.float8_e4m3fn或torch.float8_e5m2 | 与x一致 |
|scale1| Tensor | -1轴缩放因子。 | torch.float8_e8m0fnu | [T, ceil(2H/64), 2] |
|y2| Tensor | -2轴量化结果。 | torch.float8_e4m3fn或torch.float8_e5m2 | 与x一致 |
|scale2| Tensor | -2轴缩放因子。 | torch.float8_e8m0fnu | 非group为[ceil(T/64), 2H, 2]；group为[floor(T/64)+G, 2H, 2] |
|grad_weight| Tensor | weight梯度，仅在传入weight和y_origin时返回。 | 与weight一致 | [T] |

## 约束说明

- 该接口支持单算子模式和TorchAir图模式调用。
- 非group场景不传入group_index、weight和y_origin；group场景必须传入group_index。
- weight和y_origin必须同时传入；传入weight时同时返回grad_weight。
- 非连续Tensor可以传入，接口内部会转换为连续Tensor；不支持空Tensor。
- 不支持interleaved、dim、block_size等参数。
- quant_mode仅支持1；dst_type仅支持35和36；clamp_limit必须为-1或大于0；alpha必须大于0。

## 确定性计算

默认支持确定性计算。

## 调用示例

### 单算子模式调用

#### group场景

```python
import torch
import torch_npu
from cann_ops_nn_custom.ops.activation.swiglu_backward_group_quant_with_dual_axis import swiglu_group_dual_quant_backward

torch.npu.set_device(0)
grad_y = torch.randn(10240, 3072, dtype=torch.float16).npu()
x = torch.randn(10240, 6144, dtype=torch.float16).npu()
group_index = torch.tensor([2560, 5120, 7680, 10240], dtype=torch.int64).npu()
weight = torch.randn(10240, dtype=torch.float32).npu()
y_origin = torch.randn_like(grad_y)

y1, scale1, y2, scale2, grad_weight = (
    swiglu_group_dual_quant_backward(
        grad_y,
        x,
        weight=weight,
        y_origin=y_origin,
        group_index=group_index,
        clamp_limit=7.0,
        alpha=1.702,
        bias=1.0,
        quant_mode=1,
        dst_type=36,
    )
)
```

#### 非group场景

```python
import torch
import torch_npu
from cann_ops_nn_custom.ops.activation.swiglu_backward_group_quant_with_dual_axis import swiglu_group_dual_quant_backward

torch.npu.set_device(0)
grad_y = torch.randn(10240, 3072, dtype=torch.float16).npu()
x = torch.randn(10240, 6144, dtype=torch.float16).npu()

y1, scale1, y2, scale2 = swiglu_group_dual_quant_backward(
    grad_y,
    x,
    clamp_limit=-1.0,
    quant_mode=1,
    dst_type=35,
)
```

### TorchAir图模式调用

```python
import torch
import torchair
import torch_npu
from cann_ops_nn_custom.ops.activation.swiglu_backward_group_quant_with_dual_axis import swiglu_group_dual_quant_backward

torch.npu.set_device(0)
grad_y = torch.randn(10240, 3072, dtype=torch.float16).npu()
x = torch.randn(10240, 6144, dtype=torch.float16).npu()
group_index = torch.tensor([2560, 5120, 7680, 10240], dtype=torch.int64).npu()

class Model(torch.nn.Module):
    def forward(self, grad_y, x, group_index):
        return swiglu_group_dual_quant_backward(
            grad_y, x, group_index=group_index, quant_mode=1, dst_type=36
        )

model = torch.compile(
    Model().npu(),
    backend=torchair.get_npu_backend(),
    dynamic=False,
)
outputs = model(grad_y, x, group_index)
```
