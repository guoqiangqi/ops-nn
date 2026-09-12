# Torch接口：swiglu_group_dual_quant_backward

```python
swiglu_group_dual_quant_backward(
    grad_y, x, *, weight=None, y_origin=None, group_index=None,
    clamp_limit=-1.0, dim=-1, alpha=1.702, bias=1.0,
    interleaved=False, quant_mode=-1, dst_type=36, block_size=32,
)
```

该接口返回 `(grad_x, grad_weight, y1, mxscale1, y2, mxscale2)`。未传 `weight` 时 `grad_weight` 为 `None`；`quant_mode=-1` 时保持原算子逻辑且四个量化输出为空 Tensor；`quant_mode=5` 时返回 FP8 E4M3FN 或 E5M2 双轴 MX 量化结果。

`group_index` 的含义取决于 `quant_mode`：`quant_mode=-1` 沿用原算子的 count 模式；`quant_mode=5` 必须传累计终点（cumsum），例如分组大小 `[31, 65, 7]` 应传 `[31, 96, 103]`。MX 模式不会用它筛选 SwiGLU 反向输入，最后一个累计终点必须等于总行数 `T`。第二轴 scale 与 `grouped_dynamic_mx_quant` 一致，shape 为 `[floor(T/64)+G, 2H, 2]`；第 `g` 组有效 scale 从 `floor(group_start/64)+g` 行开始，组间 padding 行不参与精度比较。

MX 模式支持 Ascend950、FP16/BF16 输入、`dim=-1`、`interleaved=False`、CuBLAS scale 算法、block size 32，以及 FP8 E4M3FN（`dst_type=36`）和 E5M2（`dst_type=35`）。`weight` 为 FP32；提供 weight 时必须同时提供与 `grad_y` 对应的 `y_origin`。
