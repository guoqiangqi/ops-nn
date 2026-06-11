#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
import numpy as np

__golden__ = {
    "kernel": {
        "add_rms_norm_quant_v2": "add_rms_norm_quant_v2_golden"
    }
}


def add_rms_norm_quant_v2_golden(x1, x2, gamma, scales1,
                                  scales2=None, zero_points1=None, zero_points2=None, bias=None,
                                  axis=-1, epsilon=1e-6, div_mode=True, dst_type=0,
                                  **kwargs):
    output_dtypes = kwargs.get('output_dtypes', ('int8', 'int8', str(x1.dtype), str(x1.dtype)))
    y1_dtype = output_dtypes[0]
    y2_dtype = output_dtypes[1]

    gamma_flat = gamma.reshape(np.multiply.reduce(gamma.shape))
    scales1_flat = scales1.reshape(np.multiply.reduce(scales1.shape))
    scales2_flat = scales2.reshape(np.multiply.reduce(scales2.shape)) if scales2 is not None else None
    zp1_flat = zero_points1.reshape(np.multiply.reduce(zero_points1.shape)) if zero_points1 is not None else None
    zp2_flat = zero_points2.reshape(np.multiply.reduce(zero_points2.shape)) if zero_points2 is not None else None

    n = len(x1.shape) - len(gamma.shape)
    x_shape = x1.shape[0:n] + gamma_flat.shape
    x1_r = x1.reshape(x_shape)
    x2_r = x2.reshape(x_shape)
    reduce_axis = len(x1_r.shape) - len(gamma_flat.shape)

    input_x_dtype = x1.dtype
    add_x = (x1_r.astype(np.float32) + x2_r.astype(np.float32)) if input_x_dtype != np.float32 else x1_r + x2_r

    s1_fp32 = scales1_flat.astype(np.float32) if scales1_flat.dtype != np.float32 else scales1_flat
    s2_fp32 = scales2_flat.astype(np.float32) if (scales2_flat is not None and scales2_flat.dtype != np.float32) else scales2_flat

    if zp1_flat is not None:
        zp1_fp32 = zp1_flat.astype(np.float32) if (zp1_flat.dtype == np.int32 or scales1_flat.dtype != np.float32) else zp1_flat
    else:
        zp1_fp32 = None
    if zp2_flat is not None:
        zp2_fp32 = zp2_flat.astype(np.float32) if (zp2_flat.dtype == np.int32 or (s2_fp32 is not None and scales2_flat.dtype != np.float32)) else zp2_flat
    else:
        zp2_fp32 = None

    x_fp32 = add_x.astype(np.float32)
    variance = np.mean(np.power(x_fp32, 2), axis=reduce_axis, keepdims=True)
    rstd = 1.0 / np.sqrt(variance + epsilon)

    x_out = add_x.astype(input_x_dtype)
    x_out_fp32 = x_out.astype(np.float32)

    result_mid = x_out_fp32 * rstd

    gamma_fp32 = gamma_flat.astype(np.float32) if input_x_dtype != np.float32 else gamma_flat
    y_norm = result_mid * gamma_fp32

    output_shapes = kwargs.get('output_shapes', None)
    has_res_out = True
    if output_shapes is not None and len(output_shapes) >= 4 and output_shapes[3] is None:
        has_res_out = False

    res_out = y_norm.astype(input_x_dtype).reshape(x_shape) if has_res_out else None

    y_array = y_norm.copy()
    if bias is not None:
        bias_reshaped = bias.reshape(gamma_flat.shape)
        y_array = y_array + bias_reshaped.astype(np.float32)

    def quant_process(data, scales, zp, dtype):
        if div_mode:
            q = data / scales
        else:
            q = data * scales
        if zp is not None:
            q = q + zp
        if dtype in (np.int8, 'int8', 'float32', 'float16'):
            q = np.round(q, 0)
        if dtype == 'int8':
            q = np.clip(q, -128, 127).astype(np.int8, copy=False)
        else:
            q = np.clip(q, -128, 127).astype(np.int8, copy=False)
        return q

    y1_np = quant_process(y_array, s1_fp32, zp1_fp32, y1_dtype)

    if s2_fp32 is None and zp2_fp32 is None:
        y2_np = None
    else:
        if s2_fp32 is None:
            s2_fp32 = np.ones(gamma_flat.shape, dtype=np.float32)
        y2_np = quant_process(y_array, s2_fp32, zp2_fp32, y2_dtype)

    y1_out = y1_np.reshape(x_shape)
    y2_out = y2_np.reshape(x_shape) if y2_np is not None else None
    x_out = add_x.astype(input_x_dtype).reshape(x_shape)

    return [y1_out, y2_out, x_out, res_out]
