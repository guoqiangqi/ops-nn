#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Golden implementation for ExtendConvTranspose kernel tests."""

import numpy as np
import torch
import torch.nn.functional as F


__golden__ = {
    "kernel": {
        "extend_conv_transpose": "extend_conv_transpose_golden",
    }
}


def _spatial_values(values, data_format, name):
    values = tuple(int(value) for value in values)
    if len(values) == 3:
        return values
    if len(values) != 5:
        raise ValueError(f"{name} must contain 3 or 5 values, got {values}")
    if data_format == "NCDHW":
        return values[2], values[3], values[4]
    if data_format == "NDHWC":
        return values[1], values[2], values[3]
    raise ValueError(f"unsupported data_format {data_format}")


def _parse_pads(pads):
    pads = tuple(int(value) for value in pads)
    if len(pads) == 3:
        return pads[0], pads[0], pads[1], pads[1], pads[2], pads[2]
    if len(pads) != 6:
        raise ValueError(f"pads must contain 3 or 6 values, got {pads}")
    return pads


def _crop_asymmetric_padding(output, pads):
    pad_front, pad_back, pad_top, pad_bottom, pad_left, pad_right = pads
    crop_front = max(0, pad_front - pad_back)
    crop_back = max(0, pad_back - pad_front)
    crop_top = max(0, pad_top - pad_bottom)
    crop_bottom = max(0, pad_bottom - pad_top)
    crop_left = max(0, pad_left - pad_right)
    crop_right = max(0, pad_right - pad_left)
    depth_end = output.shape[2] - crop_back if crop_back else output.shape[2]
    height_end = output.shape[3] - crop_bottom if crop_bottom else output.shape[3]
    width_end = output.shape[4] - crop_right if crop_right else output.shape[4]
    return output[:, :, crop_front:depth_end, crop_top:height_end, crop_left:width_end]


def extend_conv_transpose_golden(input_size, x, filter, bias=None, scale=None, *, strides, pads,
                                 dilations=(1, 1, 1, 1, 1), groups=1, data_format="NDHWC",
                                 output_padding=(0, 0, 0, 0, 0), offset_x=0, fusion_mode=0,
                                 y_quant_mode=0, **kwargs):
    """Compute a logical 3D transposed convolution.

    For a Direct FZG case, ops-test-kit replaces only the Golden-side physical
    filter with its ``manual_input_logical_binaries`` companion. Consequently,
    ``filter`` here must be the logical 5-D NCDHW tensor even though the device
    receives a 4-D FRACTAL_Z tensor.
    """
    if data_format != "NCDHW":
        raise ValueError("this Golden currently supports only NCDHW")
    if x.ndim != 5 or filter.ndim != 5:
        raise ValueError(f"x and logical filter must be 5-D, got {x.shape} and {filter.shape}")
    if int(groups) <= 0:
        raise ValueError(f"groups must be positive, got {groups}")
    if int(offset_x) != 0 or int(y_quant_mode) != 0 or scale is not None:
        raise ValueError("offset_x, scale, and y_quant_mode are unsupported by this floating-point Golden")

    target_shape = tuple(int(value) for value in np.asarray(input_size).reshape(-1))
    if len(target_shape) != 5:
        raise ValueError(f"input_size must describe a 5-D output, got {target_shape}")

    stride = _spatial_values(strides, data_format, "strides")
    dilation = _spatial_values(dilations, data_format, "dilations")
    output_pad = _spatial_values(output_padding, data_format, "output_padding")
    parsed_pads = _parse_pads(pads)
    symmetric_pad = (
        min(parsed_pads[0], parsed_pads[1]),
        min(parsed_pads[2], parsed_pads[3]),
        min(parsed_pads[4], parsed_pads[5]),
    )

    x_tensor = torch.from_numpy(np.asarray(x, dtype=np.float32))
    filter_tensor = torch.from_numpy(np.asarray(filter, dtype=np.float32))
    bias_tensor = None if bias is None else torch.from_numpy(np.asarray(bias, dtype=np.float32))
    output = F.conv_transpose3d(
        x_tensor,
        filter_tensor,
        bias=bias_tensor,
        stride=stride,
        padding=symmetric_pad,
        output_padding=output_pad,
        groups=int(groups),
        dilation=dilation,
    ).numpy()
    output = _crop_asymmetric_padding(output, parsed_pads)
    if int(fusion_mode) == 1:
        output = np.maximum(output, 0)
    elif int(fusion_mode) != 0:
        raise ValueError(f"unsupported fusion_mode {fusion_mode}")
    if output.shape != target_shape:
        raise ValueError(f"computed output shape {output.shape} does not match input_size {target_shape}")

    output_dtype = kwargs.get("output_dtypes", ("float16",))[0]
    if output_dtype == "float16":
        return np.clip(output, -65504, 65504).astype(np.float16)
    if output_dtype in ("float", "float32"):
        return output.astype(np.float32)
    raise ValueError(f"unsupported output dtype {output_dtype}")
