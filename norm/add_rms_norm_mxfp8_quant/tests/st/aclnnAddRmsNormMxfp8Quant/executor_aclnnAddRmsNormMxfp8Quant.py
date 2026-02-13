#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""
ST test executor for AddRmsNormMxfp8Quant operator.

This executor implements the golden reference computation for the ATK (Ascend Test Kit)
framework. It computes:
    add_out = x1 + x2
    rms = sqrt(mean(add_out^2) + epsilon)
    norm_out = gamma * add_out / rms
    y, y_scale = mxfp8_quantize(norm_out, block_size=32)

Outputs: y (fp8), y_scale (float8_e8m0), x (residual = add_out)
"""

import math
import struct
import torch
import numpy as np
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.dataset.base_dataset import OpsDataset
from atk.tasks.backends.lib_interface.acl_wrapper import AclTensorStruct, AclFormat


# ---------------------------------------------------------------------------
# MXFP8 constants
# ---------------------------------------------------------------------------
MX_BLOCK_SIZE = 32
BF16_EMASK = 0x7f80
BF16_INF_VAL = 0x7f80
BF16_NAN_VAL = 0x7f81
LOWER_BOUND_E4M3 = 0x0400
LOWER_BOUND_E5M2 = 0x0780
BF16_EXP_INVSUB = 0x7f00
BF16_EXP_SHR_BITS = 7
FP8_E8M0_NAN_VAL = 0xFF
FP8_E8M0_SPECIAL_MIN = 0x40


# ---------------------------------------------------------------------------
# FP8 conversion helpers
# ---------------------------------------------------------------------------
def float32_to_bf16_bits(x):
    """Convert float32 numpy array to bf16 uint16 bit representation."""
    f32_bits = np.array(x, dtype=np.float32).view(np.uint32)
    return (f32_bits >> 16).astype(np.uint16)


def bf16_bits_to_float32(bits):
    """Convert bf16 uint16 bits to float32."""
    f32_bits = bits.astype(np.uint32) << 16
    return f32_bits.view(np.float32)


def _float_to_fp8_e4m3(value):
    """Convert single float to fp8_e4m3fn uint8."""
    if math.isnan(value):
        return 0x7F
    sign = 0
    if value < 0:
        sign = 1
        value = -value
    max_val = 448.0
    if value >= max_val:
        return (sign << 7) | 0x7E
    if value == 0:
        return sign << 7
    bias, man_bits = 7, 3
    min_normal = 2.0 ** (1 - bias)
    if value < min_normal:
        mantissa = value / (2.0 ** (1 - bias - man_bits))
        mantissa_int = min(int(round(mantissa)), (1 << man_bits) - 1)
        return (sign << 7) | mantissa_int
    exp = int(math.floor(math.log2(value)))
    max_exp = (1 << 4) - 2 - bias
    if exp > max_exp:
        exp = max_exp
    mantissa_float = value / (2.0 ** exp) - 1.0
    mantissa_int = int(round(mantissa_float * (1 << man_bits)))
    if mantissa_int >= (1 << man_bits):
        mantissa_int = 0
        exp += 1
        if exp > max_exp:
            return (sign << 7) | 0x7E
    biased_exp = exp + bias
    if biased_exp <= 0:
        mantissa = value / (2.0 ** (1 - bias - man_bits))
        mantissa_int = min(int(round(mantissa)), (1 << man_bits) - 1)
        return (sign << 7) | mantissa_int
    return (sign << 7) | (biased_exp << man_bits) | mantissa_int


def _float_to_fp8_e5m2(value):
    """Convert single float to fp8_e5m2 uint8."""
    if math.isnan(value):
        return 0x7F
    sign = 0
    if value < 0:
        sign = 1
        value = -value
    max_val = 57344.0
    if value > max_val:
        return (sign << 7) | 0x7B
    if math.isinf(value):
        return (sign << 7) | 0x7C
    if value == 0:
        return sign << 7
    bias, man_bits = 15, 2
    min_normal = 2.0 ** (1 - bias)
    if value < min_normal:
        mantissa = value / (2.0 ** (1 - bias - man_bits))
        mantissa_int = min(int(round(mantissa)), (1 << man_bits) - 1)
        return (sign << 7) | mantissa_int
    exp = int(math.floor(math.log2(value)))
    max_exp = (1 << 5) - 2 - bias
    if exp > max_exp:
        exp = max_exp
    mantissa_float = value / (2.0 ** exp) - 1.0
    mantissa_int = int(round(mantissa_float * (1 << man_bits)))
    if mantissa_int >= (1 << man_bits):
        mantissa_int = 0
        exp += 1
        if exp > max_exp:
            return (sign << 7) | 0x7B
    biased_exp = exp + bias
    if biased_exp <= 0:
        mantissa = value / (2.0 ** (1 - bias - man_bits))
        mantissa_int = min(int(round(mantissa)), (1 << man_bits) - 1)
        return (sign << 7) | mantissa_int
    return (sign << 7) | (biased_exp << man_bits) | mantissa_int


def mxfp8_quantize_torch(data_f32, dst_type="e4m3"):
    """
    MXFP8 quantization on float32 numpy array.
    Returns (y_quant uint8, y_scale uint8).
    """
    original_shape = data_f32.shape
    hidden_size = original_shape[-1]
    assert hidden_size % MX_BLOCK_SIZE == 0

    flat = data_f32.reshape(-1, hidden_size)
    num_rows = flat.shape[0]
    num_blocks = hidden_size // MX_BLOCK_SIZE
    exp_lower = LOWER_BOUND_E4M3 if dst_type == "e4m3" else LOWER_BOUND_E5M2
    cast_fn = _float_to_fp8_e4m3 if dst_type == "e4m3" else _float_to_fp8_e5m2

    y_quant = np.zeros_like(flat, dtype=np.uint8)
    y_scale = np.zeros((num_rows, num_blocks), dtype=np.uint8)

    for r in range(num_rows):
        for b in range(num_blocks):
            s, e = b * MX_BLOCK_SIZE, (b + 1) * MX_BLOCK_SIZE
            block = flat[r, s:e]
            bf16_bits = float32_to_bf16_bits(block)
            exp_fields = bf16_bits & BF16_EMASK
            max_exp = int(np.max(exp_fields))

            is_inf = (max_exp == BF16_INF_VAL)
            is_zero = (max_exp == 0)

            if max_exp < exp_lower and not is_zero:
                max_exp = exp_lower
            shared_exp = max_exp - exp_lower if not is_zero else 0
            mx_val = shared_exp >> BF16_EXP_SHR_BITS
            if is_inf:
                mx_val = FP8_E8M0_NAN_VAL
            elif is_zero:
                mx_val = 0
            y_scale[r, b] = np.uint8(mx_val & 0xFF)

            if is_inf:
                inv_bf16 = BF16_NAN_VAL
            elif is_zero:
                inv_bf16 = 0
            else:
                inv_bf16 = BF16_EXP_INVSUB - shared_exp
                if inv_bf16 == 0:
                    inv_bf16 = FP8_E8M0_SPECIAL_MIN
            inv_f32 = bf16_bits_to_float32(np.array([inv_bf16], dtype=np.uint16))[0]
            scaled = block * inv_f32
            for i in range(MX_BLOCK_SIZE):
                y_quant[r, s + i] = cast_fn(float(scaled[i]))

    y_quant = y_quant.reshape(original_shape)
    scale_shape = list(original_shape[:-1]) + [num_blocks]
    y_scale = y_scale.reshape(scale_shape)
    return y_quant, y_scale


@register("aclnn_add_rms_norm_mxfp8_quant")
class AddRmsNormMxfp8QuantApi(BaseApi):
    """Golden reference implementation for AddRmsNormMxfp8Quant."""

    def init_by_input_data(self, input_data: InputDataset):
        input_data.kwargs["epsilon"] = input_data.kwargs.get("epsilon", 0.000001)
        input_data.kwargs["dst_type"] = input_data.kwargs.get("dst_type", 0)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input_x1 = input_data.kwargs["x1"]
        input_x2 = input_data.kwargs["x2"]
        input_gamma = input_data.kwargs["gamma"]
        epsilon = input_data.kwargs["epsilon"]
        dst_type_int = input_data.kwargs["dst_type"]
        kernel_type = input_data.kwargs.get("kernelType", 2)  # 1=fp16, 2=bf16

        if self.device == "cpu":
            y_quant, y_scale, x_out = self.golden_compute(
                input_x1, input_x2, input_gamma, epsilon, dst_type_int, kernel_type
            )
        return y_quant, y_scale, x_out

    def golden_compute(self, x1, x2, gamma, epsilon, dst_type_int, kernel_type):
        """
        Compute golden output.

        Args:
            x1, x2: input tensors
            gamma: norm weight
            epsilon: float
            dst_type_int: 0 = fp8_e4m3fn, 1 = fp8_e5m2
            kernel_type: 1 = fp16, 2 = bf16
        """
        torchType32 = torch.float32
        dst_type_str = "e4m3" if dst_type_int == 0 else "e5m2"

        if kernel_type == 1:
            ori_type = torch.float16
        else:
            ori_type = torch.bfloat16

        # Reshape gamma to 1D
        ori_x_shape = x1.shape
        gamma_flat = gamma.reshape(-1)

        # Add
        if kernel_type == 1:
            # FP16: add in fp16
            x_out = (x1.to(ori_type) + x2.to(ori_type))
        else:
            # BF16: add in fp32 then cast
            x_fp32 = x1.to(torchType32) + x2.to(torchType32)
            x_out = x_fp32.to(ori_type)

        # RmsNorm in fp32
        x_fp32 = x_out.to(torchType32)
        variance = torch.mean(torch.pow(x_fp32, 2), dim=-1, keepdim=True)
        std = torch.sqrt(variance + epsilon)
        rstd = 1.0 / std
        normalized = x_fp32 * rstd

        # Apply gamma
        if kernel_type == 2:
            # BF16 path: multiply in bf16 precision
            normalized_ori = normalized.to(ori_type)
            gamma_ori = gamma_flat.to(ori_type)
            norm_out = (normalized_ori * gamma_ori).to(torchType32)
        else:
            # FP16 path
            normalized_fp16 = normalized.to(torch.float16)
            gamma_fp16 = gamma_flat.to(torch.float16)
            norm_out = (normalized_fp16 * gamma_fp16).to(torchType32)

        # MXFP8 quantize
        norm_out_np = norm_out.numpy()
        hidden_size = norm_out_np.shape[-1]

        # Pad to multiple of 32 if needed
        pad = 0
        if hidden_size % MX_BLOCK_SIZE != 0:
            pad = MX_BLOCK_SIZE - (hidden_size % MX_BLOCK_SIZE)
            pad_width = [(0, 0)] * (len(norm_out_np.shape) - 1) + [(0, pad)]
            norm_out_np = np.pad(norm_out_np, pad_width, mode='constant', constant_values=0)

        y_quant_np, y_scale_np = mxfp8_quantize_torch(norm_out_np, dst_type_str)

        if pad > 0:
            y_quant_np = y_quant_np[..., :hidden_size]

        # Convert outputs back to torch tensors
        y_quant = torch.from_numpy(y_quant_np.astype(np.uint8))
        y_scale = torch.from_numpy(y_scale_np.astype(np.uint8))

        return y_quant, y_scale, x_out


@register("sample_aclnn_api")
class SampleAclnnApi(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        del input_data.kwargs["kernelType"]
        input_args, output_packages = super().init_by_input_data(input_data)
        return input_args, output_packages

    def after_call(self, output_packages):
        output1, output2, output3 = super().after_call(output_packages)
        return output1, output2, output3
