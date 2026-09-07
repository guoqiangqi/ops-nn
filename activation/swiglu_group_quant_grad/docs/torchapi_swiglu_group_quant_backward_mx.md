# torch 接口：swiglu_group_quant_backward_mx

```python
swiglu_group_quant_backward_mx(
    grad_y, x, *, weight=None, y_origin=None, group_index=None,
    clamp_limit=-1.0, dim=-1, alpha=1.702, bias=1.0,
    interleaved=False, quant_mode=5, dst_type=36, block_size=32,
)
```

该接口返回 `(grad_x, grad_weight, y1, mxscale1, y2, mxscale2)`。未传 `weight` 时 `grad_weight` 为 `None`；`quant_mode=-1` 时四个量化输出为空 Tensor。

`group_index` 使用 count 模式，例如 `[31, 65, 7]` 表示三组大小，`keep=103`。第二轴 scale 采用紧凑排布，shape 为 `[ceil(31/64)+ceil(65/64)+ceil(7/64), 2H, 2]`。

当前支持 Ascend950、FP16/BF16 输入（`quant_mode=5` 不支持 FP32）、`interleaved=False`、CuBALS、block size 32，以及 FP8 E4M3FN/E5M2。`weight` 为 FP32；提供 weight 时必须同时提供与 `grad_y` 对应的 `y_origin`。
