# Torch接口：swiglu_group_dual_quant_backward

接口位于独立的新算子 Python 包：

```python
from cann_ops_nn_custom.ops.activation.swiglu_backward_group_quant_with_dual_axis import (
    swiglu_group_dual_quant_backward,
)
```

```python
swiglu_group_dual_quant_backward(
    grad_y, x, *, weight=None, y_origin=None, group_index=None,
    clamp_limit=-1.0, alpha=1.0, bias=0.0,
    quant_mode=1, dst_type=36,
)
```

非group场景返回 `(y1, mxscale1, y2, mxscale2)`；group场景额外返回 `grad_weight`。

- `quant_mode` 默认为 `1`，当前仅支持 `1`。
- `quant_mode=1`：执行带 clamp/weight 的变体 SwiGLU 反向和双轴 MX 量化。SwiGLU 计算覆盖全部 `T` 行，不使用 `group_index` 筛选；`group_index` 仅用于第 -2 轴分组量化，必须是 cumsum 端点，严格递增且最后一个值等于 `T`。

MX 输出中，`y1/y2` 为 `[T, 2H]`，`mxscale1` 为 `[T, ceil(2H/64), 2]`；传入 `G` 个分组端点时，`mxscale2` 为 `[floor(T/64)+G, 2H, 2]`，组间 padding 不参与精度比较。

- 当前支持 Ascend950、二维 [T, 2H] 的 FP16/BF16 输入、CuBLAS scale 算法、block size 32，以及 FP8 E4M3FN (dst_type=36) 和 E5M2 (dst_type=35)。不提供 dim、interleaved 或 block_size 参数。weight 支持 FP16/BF16/FP32，shape 为 [T]，并与 y_origin 同时传入。
