#!/usr/bin/env python3
# -*- coding: UTF-8 -*-

# Third-Party Packages
import numpy as np
import tbetoolkits
from .registry import register_golden


@register_golden(["add_rms_norm_quant"])
def add_rms_norm_quant(context: "tbetoolkits.UniversalTestcaseStructure"):
    import torch
    from tbetoolkits.utilities import numpy_float8_e5m2, numpy_hifloat8, numpy_float8_e4m3fn

    input_x1, input_x2, input_gamma, input_scales1, input_scales2, \
        input_zero_points1, input_zero_points2 = context.input_arrays[:7]
    input_beta = context.input_arrays[7] if len(context.input_arrays) > 7 else None


    y1_dtype = str(context.output_dtypes[0])
    y2_dtype = str(context.output_dtypes[1])

    epsilon = context.other_runtime_params.get("epsilon", 1e-6)
    divMode = context.other_runtime_params.get("div_mode", True)


    n = len(input_x1.shape) - len(input_gamma.shape)

    input_gamma = input_gamma.reshape(np.multiply.reduce(input_gamma.shape))
    input_scales1 = input_scales1.reshape(np.multiply.reduce(input_scales1.shape))
    if input_scales2 is not None:
        input_scales2 = input_scales2.reshape(np.multiply.reduce(input_scales2.shape))
    if input_zero_points1 is not None:
        input_zero_points1 = input_zero_points1.reshape(np.multiply.reduce(input_zero_points1.shape))
    if input_zero_points2 is not None:
        input_zero_points2 = input_zero_points2.reshape(np.multiply.reduce(input_zero_points2.shape))

    x_shape = input_x1.shape[0:n] + input_gamma.shape
    input_x1 = input_x1.reshape(x_shape)
    input_x2 = input_x2.reshape(x_shape)

    len_shape_x = len(input_x1.shape)
    len_shape_gamma = len(input_gamma.shape)
    axis = len_shape_x - len_shape_gamma

    input_x_dtype = input_x1.dtype
    input_scales_dtype = input_scales1.dtype
    if input_zero_points1 is not None:
        input_zp_dtype = input_zero_points1.dtype
    if input_zero_points2 is not None:
        input_zp_dtype = input_zero_points2.dtype

    if input_x_dtype == np.float32:
        add_x = input_x1 + input_x2
    elif input_x_dtype == np.float16:
        add_x = (input_x1.astype(np.float32) + input_x2.astype(np.float32))
    else:
        add_x = (input_x1.astype(np.float32) + input_x2.astype(np.float32))

    if input_scales_dtype is not np.float32:
        input_scales1 = input_scales1.astype(np.float32)
    if input_scales2 is not None and input_scales_dtype is not np.float32:
        input_scales2 = input_scales2.astype(np.float32)
    if input_zero_points1 is not None:
        if input_zp_dtype == np.int32:
            input_zero_points1 = input_zero_points1.astype(np.float32)
        elif input_scales_dtype is not np.float32:
            input_zero_points1 = input_zero_points1.astype(np.float32)
    if input_zero_points2 is not None:
        if input_zp_dtype == np.int32:
            input_zero_points2 = input_zero_points2.astype(np.float32)
        elif input_scales_dtype is not np.float32:
            input_zero_points2 = input_zero_points2.astype(np.float32)

    x_fp32 = add_x.astype(np.float32)
    variance = np.mean(np.power(x_fp32, 2), axis=axis, keepdims=True)
    std = np.sqrt(variance + epsilon)
    rstd = 1 / std
    result_mid = x_fp32.astype(np.float16).astype(np.float32) * rstd

    if input_x_dtype == np.float32:
        y_array = result_mid * input_gamma
    elif input_x_dtype == np.float16:
        input_gamma_fp32 = input_gamma.astype(np.float32)
        y_array = result_mid * input_gamma_fp32
    else:
        input_gamma_fp32 = input_gamma.astype(np.float32)
        y_array = result_mid * input_gamma_fp32

    if input_beta is not None:
        beta_reshaped = input_beta.reshape(input_gamma.shape)
        y_array = y_array + beta_reshaped.astype(np.float32)

    def quant_process(y_array, scales, zero_points, dtype):
        if divMode:
            y_quant = y_array / scales
        else:
            y_quant = y_array * scales
        if zero_points is not None:
            y_quant = y_quant + zero_points

        if dtype in (np.int8, np.float32, np.float16):
            y_quant = np.round(y_quant, 0)

        if dtype == "int8":
            y_quant = np.clip(y_quant, -128, 127)
            y_quant = y_quant.astype(np.int8, copy=False)
        elif dtype == "hifloat8":
            y_quant = y_quant.astype(numpy_hifloat8(), copy=False)
        elif dtype == "float8_e5m2":
            y_quant = y_quant.astype(numpy_float8_e5m2(), copy=False)
        elif dtype == "float8_e4m3fn":
            y_quant = y_quant.astype(numpy_float8_e4m3fn(), copy=False)
        else:
            raise ValueError(f"Unsupported dtype: {dtype}")

        return y_quant

    y1_np = quant_process(y_array, input_scales1, input_zero_points1, y1_dtype)

    if input_scales2 is None and input_zero_points2 is None:
        y2_np = None
    else:
        if input_scales2 is None:
            input_scales2 = np.ones(input_gamma.shape, dtype=np.float32)
        y2_np = quant_process(y_array, input_scales2, input_zero_points2, y2_dtype)

    final_shape = input_x1.shape

    return y1_np.reshape(final_shape), \
           y2_np.reshape(final_shape) if y2_np is not None else None, \
           add_x.astype(input_x_dtype).reshape(final_shape)
