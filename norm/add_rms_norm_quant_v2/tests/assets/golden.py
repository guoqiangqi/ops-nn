#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Golden function for add_rms_norm_quant_v2 operator.

Formula:
    x = x1 + x2
    rstd = rsqrt(mean(x^2, axis) + epsilon)
    resOut = x * rstd * gamma (WITHOUT bias)
    norm = x * rstd * gamma
    norm_bias = norm + bias (if bias exists)
    y1 = quant(norm_bias, scales1, zero_points1)
    y2 = quant(norm_bias, scales2, zero_points2) (if scales2 exists)

Quantization (div_mode=true):  y = round(norm_bias / scale + zero_point), clamp to int8
Quantization (div_mode=false): y = round(norm_bias * scale + zero_point), clamp to int8

Key differences from V1:
- resOut = x * rstd * gamma (WITHOUT bias), whereas V1 doesn't have resOut
- bias is the new name for beta
- x output is optional
- resOut output is optional
"""

import numpy as np

__golden__ = {
    "kernel": {
        "add_rms_norm_quant_v2": "add_rms_norm_quant_v2_golden"
    }
}


def _to_torch_tensor(arr, dtype_str):
    """Convert numpy array to torch tensor, handling bfloat16 specially."""
    import torch
    if arr is None:
        return None
    if dtype_str == 'bfloat16':
        return torch.from_numpy(arr.view(np.float16)).view(torch.bfloat16)
    else:
        return torch.from_numpy(arr)


def _to_torch_tensor_auto(arr):
    """Convert numpy array to torch tensor, auto-detecting bfloat16."""
    import torch
    if arr is None:
        return None
    arr_dtype = arr.dtype
    if hasattr(arr_dtype, 'name') and arr_dtype.name == 'bfloat16':
        return torch.from_numpy(arr.view(np.float16)).view(torch.bfloat16)
    return torch.from_numpy(arr)


def _from_torch_tensor(tensor, dtype_str):
    """Convert torch tensor back to numpy array."""
    import torch
    if dtype_str == 'bfloat16':
        return tensor.view(torch.float16).numpy().view(np.dtype('bfloat16'))
    else:
        return tensor.numpy()


def _dst_type_to_dtype_str(dst_type):
    """
    Map dst_type integer to dtype string.
    dst_type=2  → int8 (default)
    dst_type=34 → hifloat8 (Ascend FP8)
    dst_type=36 → float8_e4m3fn (standard FP8)
    """
    if dst_type == 34:
        return 'hifloat8'
    elif dst_type == 36:
        return 'float8_e4m3fn'
    else:
        # Default: dst_type=2 or any other → int8
        return 'int8'


def _quantize(norm_bias, scale, zero_point, div_mode, target_dtype='int8'):
    """
    Quantize norm_bias using scale and zero_point.
    div_mode=True:  y = round(norm_bias / scale + zero_point)
    div_mode=False: y = round(norm_bias * scale + zero_point)

    target_dtype controls the output type:
    - 'int8': clamp to [-128, 127], round, cast to int8
    - 'hifloat8': round, cast to hifloat8 (no int8 clamping)
    - 'float8_e4m3fn': round, cast to float8_e4m3fn (no int8 clamping)
    """
    import torch
    if div_mode:
        result = torch.round(norm_bias / scale)
    else:
        result = torch.round(norm_bias * scale)

    if zero_point is not None:
        result = result + zero_point

    if target_dtype == 'int8':
        # Clamp to int8 range [-128, 127]
        result = torch.clamp(result, -128, 127)
        return result.to(torch.int8)
    elif target_dtype == 'hifloat8':
        # FP8: no int8 clamping, convert to float32 numpy then cast via en_dtypes
        result_fp32 = result.to(torch.float32).numpy()
        from en_dtypes import hifloat8
        return result_fp32.astype(hifloat8)
    elif target_dtype == 'float8_e4m3fn':
        # FP8: no int8 clamping, convert to float32 numpy then cast via ml_dtypes
        result_fp32 = result.to(torch.float32).numpy()
        from ml_dtypes import float8_e4m3fn
        return result_fp32.astype(float8_e4m3fn)
    else:
        raise ValueError(f"Unsupported target_dtype: {target_dtype}")


def add_rms_norm_quant_v2_golden(x1, x2, gamma, scales1, scales2=None,
                                  zero_points1=None, zero_points2=None, bias=None,
                                  axis=-1, epsilon=1e-6, div_mode=True, dst_type=2, **kwargs):
    """
    Golden function for add_rms_norm_quant_v2.

    Args:
        x1, x2, gamma: Input tensors (numpy arrays)
        scales1: Per-element scale for y1 (required)
        scales2: Per-element scale for y2 (optional)
        zero_points1: Per-element zero point for y1 (optional)
        zero_points2: Per-element zero point for y2 (optional)
        bias: Bias added after normalization (optional, renamed from beta in V1)
        axis: Normalization axis (default -1)
        epsilon: Small constant for numerical stability (default 1e-6)
        div_mode: If True, divide by scale; if False, multiply by scale (default True)
        **kwargs: Additional metadata (short_soc_version, testcase_name, etc.)

    Returns:
        [y1, y2, x, resOut] as numpy arrays.
        y2 is None if scales2 is not provided.
        x and resOut are always returned (same dtype as input).
    """
    import torch

    x1_dtype = x1.dtype
    dtype_str = x1_dtype.name

    # Convert inputs to torch tensors
    x1_t = _to_torch_tensor(x1, dtype_str)
    x2_t = _to_torch_tensor(x2, dtype_str)
    gamma_t = _to_torch_tensor(gamma, dtype_str)

    # x = x1 + x2 (compute in fp32 for precision)
    x_fp32 = x1_t.to(torch.float32) + x2_t.to(torch.float32)

    # Compute rstd = rsqrt(mean(x^2, axis) + epsilon)
    # The normalization axis is the last len(gamma.shape) dimensions
    num_norm_dims = len(gamma.shape)
    if num_norm_dims == 0:
        num_norm_dims = 1

    x_shape = x_fp32.shape
    outer_shape = x_shape[:-num_norm_dims] if num_norm_dims < len(x_shape) else ()
    inner_size = int(np.prod(x_shape[-num_norm_dims:])) if num_norm_dims <= len(x_shape) else int(np.prod(x_shape))

    if len(outer_shape) == 0:
        # 1D case: x and gamma have same shape
        x_reshaped = x_fp32.reshape(-1, inner_size)
        mean_sq = (x_reshaped ** 2).mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(mean_sq + epsilon)
        rstd = rstd.reshape(1)
        rstd = rstd.expand_as(x_fp32)
    else:
        x_reshaped = x_fp32.reshape(*outer_shape, inner_size)
        mean_sq = (x_reshaped ** 2).mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(mean_sq + epsilon)
        rstd_shape = list(outer_shape) + [1] * num_norm_dims
        rstd = rstd.reshape(rstd_shape)

    # resOut = x * rstd * gamma (WITHOUT bias)
    res_out_fp32 = x_fp32 * rstd * gamma_t.to(torch.float32)

    # norm_bias = resOut + bias (if bias exists)
    if bias is not None:
        bias_t = _to_torch_tensor(bias, dtype_str)
        norm_bias_fp32 = res_out_fp32 + bias_t.to(torch.float32)
    else:
        norm_bias_fp32 = res_out_fp32

    output_dtypes = kwargs.get('output_dtypes', None)
    y1_dtype_str = _dst_type_to_dtype_str(dst_type)
    y2_dtype_str = _dst_type_to_dtype_str(dst_type)
    if output_dtypes is not None and len(output_dtypes) >= 2:
        y1_dtype_str = str(output_dtypes[0])
        y2_dtype_str = str(output_dtypes[1])

    # Quantize y1
    scales1_t = _to_torch_tensor_auto(scales1).to(torch.float32)
    if zero_points1 is not None:
        zp1_t = _to_torch_tensor_auto(zero_points1).to(torch.float32)
    else:
        zp1_t = None

    y1 = _quantize(norm_bias_fp32, scales1_t, zp1_t, div_mode, target_dtype=y1_dtype_str)

    # Quantize y2 only when scales2 or zeroPoints2 is provided (matches kernel: HAS_Y2 = HAS_SCALE2 || HAS_ZEROPOINTS2)
    # When both are None, the kernel does not compute y2Out — return None so TTK skips this output
    if scales2 is not None or zero_points2 is not None:
        if scales2 is not None:
            scales2_t = _to_torch_tensor_auto(scales2).to(torch.float32)
        else:
            scales2_t = scales1_t  # fallback to scales1 when only zeroPoints2 is provided
        if zero_points2 is not None:
            zp2_t = _to_torch_tensor_auto(zero_points2).to(torch.float32)
        else:
            zp2_t = None
        y2 = _quantize(norm_bias_fp32, scales2_t, zp2_t, div_mode, target_dtype=y2_dtype_str)
    else:
        y2 = None

    # _quantize returns numpy for FP8, torch for int8
    y1_np = y1.numpy() if isinstance(y1, torch.Tensor) else y1
    y2_np = y2.numpy() if isinstance(y2, torch.Tensor) else y2

    # Convert x back to input dtype
    x_out = x_fp32.to(x1_t.dtype)
    res_out = res_out_fp32.to(x1_t.dtype)

    x_np = _from_torch_tensor(x_out, dtype_str)
    res_out_np = _from_torch_tensor(res_out, dtype_str)

    # Check if resOut is expected by examining output info from kwargs
    output_shapes = kwargs.get('output_shapes', None)
    has_res_out = True
    if output_dtypes is not None and len(output_dtypes) < 4:
        has_res_out = False
    elif output_shapes is not None and len(output_shapes) < 4:
        has_res_out = False
    elif output_shapes is not None and len(output_shapes) >= 4 and output_shapes[3] is None:
        has_res_out = False
    elif output_dtypes is not None and len(output_dtypes) >= 4 and output_dtypes[3] is None:
        has_res_out = False

    if not has_res_out:
        return [y1_np, y2_np, x_np]

    return [y1_np, y2_np, x_np, res_out_np]
