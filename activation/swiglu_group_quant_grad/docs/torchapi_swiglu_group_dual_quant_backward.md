# Torch接口：swiglu_group_dual_quant_backward

新接口与原接口位于同一个 Python 包：

```python
from cann_ops_nn_custom.ops.activation.swiglu_group_quant_grad import (
    swiglu_group_quant_backward,
    swiglu_group_dual_quant_backward,
)
```

```python
swiglu_group_dual_quant_backward(
    grad_y, x, *, weight=None, y_origin=None, group_index=None,
    clamp_limit=-1.0, dim=-1, alpha=1.702, bias=1.0,
    interleaved=False, quant_mode=5, dst_type=36, block_size=32,
)
```

接口返回 `(grad_x, grad_weight, y1, mxscale1, y2, mxscale2)`。

- `quant_mode=-1`：复用原 `SwigluGroupQuantGrad` 反向路径，`group_index` 为 count 模式，四个量化输出为空 Tensor。
- `quant_mode=5`：执行带 clamp/weight 的变体 SwiGLU 反向和双轴 MX 量化。SwiGLU 计算覆盖全部 `T` 行，不使用 `group_index` 筛选；`group_index` 仅用于第 -2 轴分组量化，必须是 cumsum 端点，单调不降且最后一个值等于 `T`。

MX 输出中，`y1/y2` 为 `[T, 2H]`，`mxscale1` 为 `[T, ceil(2H/64), 2]`；传入 `G` 个分组端点时，`mxscale2` 为 `[floor(T/64)+G, 2H, 2]`，组间 padding 不参与精度比较。

当前支持 Ascend950、FP16/BF16 输入、`dim=-1`、`interleaved=False`、CuBLAS scale 算法、block size 32，以及 FP8 E4M3FN（`dst_type=36`）和 E5M2（`dst_type=35`）。`weight` 必须为 FP32、shape 为 `grad_y.shape[:-1] + [1]`，并与 `y_origin` 同时传入。
