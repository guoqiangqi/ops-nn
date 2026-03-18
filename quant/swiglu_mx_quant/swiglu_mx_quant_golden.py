import numpy as np
import ttk
from .registry import register_golden
import functools
from ttk.utilities import numpy_int4

def swiglu(x, dim=-1, swiglu_mode=0, activate_left=False, clamp_limit=7.0, glu_alpha=1.702, glu_bias=1.0):
    """
    SwiGLU activation: split x along dim, compute SiLU(gate) * up
    """
    import torch
    import torch.nn.functional as F
    if swiglu_mode == 0:
        x = torch.chunk(x, 2, dim=dim)
        return F.silu(x[0]) * x[1] if activate_left else F.silu(x[1]) * x[0]
    else:
        x_0 = x[..., ::2]
        x_1 = x[..., 1::2]
        x_0 = x_0.clamp(min=None, max=clamp_limit)
        x_1 = x_1.clamp(min=-clamp_limit, max=clamp_limit)
        x_0 = x_0 * torch.sigmoid(glu_alpha * x_0)
        return x_0 * (x_1 + glu_bias)

@register_golden(["swiglu_mx_quant"])
def _swiglu_mx_quant(context: "ttk.UniversalTestcaseStructure"):
    import math
    import torch
    from ml_dtypes import bfloat16
    from ttk.utilities import DATA_TYPE_INT_TO_STR, numpy_to_torch_tensor, torch_to_numpy_tensor, mx_quantize, grouped_mx_quantize
    from ttk.utilities import numpy_float4_e2m1, numpy_float4_e1m2, numpy_float8_e4m3fn, numpy_float8_e5m2, numpy_float8_e8m0

    input_x = context.input_arrays[0].reshape(context.stc_inputs[0])
    group_idx = context.input_arrays[1]
    has_group_idx = False
    if group_idx is not None:
        has_group_idx = True
    # Get attributes
    activate_left = context.other_compilation_params.get("activate_left", False)
    activate_dim = context.other_compilation_params.get("activate_dim", -1)
    swiglu_mode = context.other_compilation_params.get("swiglu_mode", 0)
    clamp_limit = context.other_compilation_params.get("clamp_limit", 7.0)
    glu_alpha = context.other_compilation_params.get("glu_alpha", 1.702)
    glu_bias = context.other_compilation_params.get("glu_bias", 1.0)
    group_mode = context.other_compilation_params.get("group_mode", 0)
    axis = context.other_compilation_params.get("axis", -1)
    dst_type = context.other_compilation_params.get("dst_type", 40)
    round_mode = context.other_compilation_params.get("round_mode", "rint")
    scale_alg = context.other_compilation_params.get("scale_alg", 0)
    max_dtype_value = context.other_compilation_params.get("max_dtype_value", 0.0)
    
    block_size = 32

    # Convert dst_type enum to string
    dst_type_str = DATA_TYPE_INT_TO_STR[dst_type]
    axis = axis if axis > 0 else axis + input_x.ndim
    activate_dim = activate_dim if activate_dim > 0 else activate_dim + input_x.ndim

    x_dtype = input_x.dtype
    if "float16" in str(x_dtype) or "bfloat16" in str(x_dtype):
        x_fp32 = input_x.astype(np.float32)
    else:
        x_fp32 = input_x
    
    x_t = numpy_to_torch_tensor(x_fp32)
    swiglu_result_np = torch_to_numpy_tensor(swiglu(x_t, dim=activate_dim, swiglu_mode=swiglu_mode, activate_left=activate_left, clamp_limit=clamp_limit, glu_alpha=glu_alpha, glu_bias=glu_bias))

    # Convert back to original dtype for quantization
    if "float16" in str(x_dtype):
        swiglu_result_np = swiglu_result_np.astype(np.float16, copy=False)
    elif "bfloat16" in str(x_dtype):
        swiglu_result_np = swiglu_result_np.astype(bfloat16, copy=False)

    if has_group_idx:
        start = 0
        y_shape = list(input_x.shape)
        y_shape[-1] = y_shape[-1] // 2

        if dst_type_str == "float4_e2m1":
            y = np.zeros(y_shape).astype(numpy_float4_e2m1())
        elif dst_type_str == "float4_e1m2":
            y = np.zeros(y_shape).astype(numpy_float4_e1m2())
        elif  dst_type_str == "float8_e4m3fn":
            y = np.zeros(y_shape).astype(numpy_float8_e4m3fn())
        elif  dst_type_str == "float8_e5m2":
            y = np.zeros(y_shape).astype(numpy_float8_e5m2())

        y = np.nam_to_num(y, nan=0.0)
        scale_shape = y_shape
        scale_shape[-1] = math.ceil(scale_shape[-1] / 64)
        scale_shape.append(2)
        scale = np.zeros(scale_shape).astype(numpy_float8_e8m0())
        scale = np.nam_to_num(scale, nan=0.0)

        for group_value in group_idx:
            scale_part, y_part = mx_quantize(res[start : start + group_value], mx_ele_dtype=dst_type_str, axis=axis,
                                            block_size=block_size, round_mode=round_mode, scale_alg=scale_alg)
            scale_part = scale_part.reshape(*scale_part.shape[:-1], scale_part[-1] // 2, 2)
            scale[start : start + group_value, :, :] = scale_part
            y[start : start + group_value, :] = y_part
            start += group_value
    else:
        # Standard MX quantization
        scale, y = mx_quantize(
            swiglu_result_np,
            mx_ele_dtype=dst_type_str,
            axis=axis,
            block_size=block_size,
            round_mode=round_mode,
            scale_alg=scale_alg
        )
    return y, scale