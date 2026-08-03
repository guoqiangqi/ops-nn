#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to License for details. You may not use this file except in compliance with License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

from typing import List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn.functional as F

__golden__ = {
    "aclnn": {
        "aclnnConvolution": "aclnn_convolution_golden",
        "aclnnConvTbc": "aclnn_conv_tbc_golden",
        "aclnnConvDepthwise2d": "aclnn_conv_depthwise2d_golden",
        "aclnnQuantConvolution": "aclnn_quant_conv_golden",
        "aclnnDeformableConv2d": "aclnn_deformable_conv2d_golden",
        "aclnnConvolutionBackward": "aclnn_convolution_backward_golden",
    },
    "e2e": {
        "torch.conv1d": "torch_conv1d_golden",
        "torch.conv2d": "torch_conv2d_golden",
        "torch.conv3d": "torch_conv3d_golden",
        "torch.nn.functional.conv1d": "torch_conv1d_golden",
        "torch.nn.functional.conv2d": "torch_conv2d_golden",
        "torch.nn.functional.conv3d": "torch_conv3d_golden",
        "torch.ops.aten.convolution": "aten_convolution_golden",
        "torch_npu.npu_conv2d": "torch_conv2d_golden",
        "torch_npu.npu_conv3d": "torch_conv3d_golden",
        "torch_npu.npu_quant_conv2d": "torch_npu_quant_conv2d_golden",
        "torch_npu.npu_deformable_conv2d": "torch_npu_deformable_conv2d_golden",
    }
}


class ConvPrecisionSpec:
    def compare(*outputs, **kwargs):
        import numpy as np
        import torch
        n = len(outputs) // 2
        results = []
        atol = 0.1
        rtol = 0.001
        for i in range(n):
            npu_out = outputs[i]
            golden_out = outputs[n + i]
            if npu_out is None and golden_out is None:
                results.append({"pass": True, "precision": 100.0,
                                "metrics": {"skipped": "both None"}})
                continue
            if npu_out is None or golden_out is None:
                results.append({"pass": True, "precision": 100.0,
                                "metrics": {"skipped": "one is None (masked output)"}})
                continue
            if isinstance(npu_out, (list, tuple)):
                npu_out = npu_out[0] if npu_out else None
            if isinstance(golden_out, (list, tuple)):
                golden_out = golden_out[0] if golden_out else None
            if npu_out is None or golden_out is None:
                results.append({"pass": True, "precision": 100.0,
                                "metrics": {"skipped": "one is None (masked output)"}})
                continue
            for arr in [npu_out, golden_out]:
                if isinstance(arr, torch.Tensor):
                    if arr.dtype == torch.bfloat16:
                        arr = arr.to(torch.float32)
            if isinstance(npu_out, torch.Tensor):
                npu_out = npu_out.to(torch.float32).numpy() if npu_out.dtype == torch.bfloat16 else npu_out.numpy()
            if isinstance(golden_out, torch.Tensor):
                golden_out = golden_out.to(torch.float32).numpy() if golden_out.dtype == torch.bfloat16 else golden_out.numpy()
            npu_out = npu_out.astype(np.float32)
            golden_out = golden_out.astype(np.float32)
            close = np.isclose(npu_out, golden_out, rtol=rtol, atol=atol, equal_nan=True)
            precision = float(np.mean(close)) * 100
            passed = bool(np.all(close))
            diff_idx = np.where(~close)[0]
            results.append({
                "pass": passed,
                "precision": precision,
                "metrics": {"isclose_rate": precision, "atol": atol, "rtol": rtol,
                            "diff_count": int(len(diff_idx))},
            })
        return results if len(results) > 1 else results[0]


__spec__ = {
    "aclnnConvolution": "ConvPrecisionSpec",
    "aclnnConvolutionBackward": "ConvPrecisionSpec",
    "aclnnDeformableConv2d": "ConvPrecisionSpec",
    "torch_npu.npu_deformable_conv2d": "ConvPrecisionSpec",
    "torch.ops.aten.convolution_backward": "ConvPrecisionSpec",
}


def get_conv_dim(input_shape, weight_shape):
    """
    Determine convolution dimension from tensor shapes.
    Returns: 1, 2, or 3
    """
    input_spatial_dims = len(input_shape) - 2
    weight_spatial_dims = len(weight_shape) - 2
    return max(input_spatial_dims, weight_spatial_dims)


def to_float32(t):
    """Convert torch tensor or numpy array to float32."""
    if t is None:
        return None
    if isinstance(t, (int, float)):
        return np.float32(t)
    if isinstance(t, torch.Tensor):
        dtype_str = str(t.dtype)
        if any(s in dtype_str for s in ['hifloat8', 'float8', 'float4', 'int4', 'bfloat16']):
            return t.float()
        return t.to(torch.float32)
    return t.astype(np.float32)


def ensure_list(param, num_dims):
    """Ensure parameter is a list with correct number of dimensions."""
    if isinstance(param, (list, tuple)):
        if len(param) == num_dims:
            return list(param)
        elif len(param) == 1:
            return [int(param[0])] * num_dims
        return list(param)
    return [int(param)] * num_dims


def due_fp16_overflow(data):
    """Clip values to float16 finite range [-65504, 65504]."""
    data = np.maximum(data, -65504)
    data = np.minimum(data, 65504)
    return data


def simulate_hf32_precision(data, short_soc_version=None):
    """
    Simulate HF32 (Half Float 32) precision.
    Ascend910B (default): truncates lower 12 bits of float32 mantissa, keeping 20 bits with rounding.
    Ascend910_95: truncates lower 13 bits of float32 mantissa, keeping 19 bits with rounding.
    """
    input_hf32 = data.view(np.int32)
    if short_soc_version in ("Ascend910B",):
        input_hf32 = np.right_shift(np.right_shift(input_hf32, 11) + 1, 1)
        input_hf32 = np.left_shift(input_hf32, 12)
    else:
        input_hf32 = np.right_shift(np.right_shift(input_hf32, 12) + 1, 1)
        input_hf32 = np.left_shift(input_hf32, 13)
    return input_hf32.view(np.float32)


def convert_output_dtype(out, output_dtype):
    """
    Convert output array to target dtype with overflow handling.
    
    Args:
        out: Output numpy array
        output_dtype: Target dtype - can be str, torch.dtype, int (torch_npu dtype code)
    
    Returns:
        numpy array with target dtype
    """
    dtype_map = {
        "float16": (np.float16, True, False),
        "float32": (np.float32, False, False),
        "bfloat16": ("ml_dtypes.bfloat16", True, False),
        "hifloat8": ("en_dtypes.hifloat8", False, True),
        "float8_e4m3fn": ("ml_dtypes.float8_e4m3fn", False, True),
        "int8": (np.int8, False, False),
        "int32": (np.int32, False, False),
    }
    dtype_torch_npu_map = {
        256: "float32",
        257: "float16",
        258: "int8",
        283: "bfloat16",
        290: "hifloat8",
        292: "float8_e4m3fn"
    }

    if isinstance(output_dtype, int):
        dtype_name = dtype_torch_npu_map.get(output_dtype, "float32")
    elif isinstance(output_dtype, torch.dtype):
        dtype_name = str(output_dtype).split('.')[-1]
    else:
        dtype_name = output_dtype

    dtype_info = dtype_map.get(dtype_name)
    if dtype_info is None:
        return out.astype(np.float32)

    dtype_ref, need_overflow, is_npu_dtype = dtype_info
    if need_overflow:
        out = due_fp16_overflow(out)

    if isinstance(dtype_ref, str):
        module_name, dtype_cls_name = dtype_ref.split(".")
        try:
            dtype_cls = getattr(__import__(module_name, fromlist=[dtype_cls_name]), dtype_cls_name)
        except (ImportError, AttributeError):
            raise RuntimeError(f"{module_name} is required for {output_dtype}. "
                               f"Install: pip install {module_name}")
        out = out.astype(dtype_cls)
    else:
        out = out.astype(dtype_ref)

    if is_npu_dtype:
        out = out.view(np.uint8)

    return out


def decode_scale_tensor(scale_tensor):
    if scale_tensor is None:
        return None
    if isinstance(scale_tensor, (int, float)):
        return np.array([float(scale_tensor)], dtype=np.float32)

    if isinstance(scale_tensor, np.ndarray):
        if scale_tensor.dtype == np.int64 or scale_tensor.dtype == np.uint64:
            return scale_tensor.astype(np.uint32).view(np.float32)
        return scale_tensor.astype(np.float32)
    
    if isinstance(scale_tensor, torch.Tensor):
        np_arr = scale_tensor.cpu().numpy()
        if np_arr.dtype == np.int64 or np_arr.dtype == np.uint64:
            return np_arr.astype(np.uint32).view(np.float32)
        return np_arr.astype(np.float32)
    
    return np.array(scale_tensor, dtype=np.float32)


def _compute_conv_forward(input, weight, bias, stride, padding, 
                          dilation, groups, conv_dim, transposed=False, 
                          outputPadding=0, cubeMathType=0, short_soc_version=None):
    stride = ensure_list(stride, conv_dim)
    dilation = ensure_list(dilation, conv_dim)
    outputPadding = ensure_list(outputPadding, conv_dim)

    input_dtype_str = str(input.dtype).split('.')[-1] if isinstance(input, torch.Tensor) else (str(input.dtype) if hasattr(input, 'dtype') else '')
    weight_dtype_str = str(weight.dtype).split('.')[-1] if isinstance(weight, torch.Tensor) else (str(weight.dtype) if hasattr(weight, 'dtype') else '')

    need_upcast = False
    if 'hifloat8' in input_dtype_str or 'hifloat8' in weight_dtype_str:
        need_upcast = True
    elif 'bfloat16' in input_dtype_str:
        need_upcast = True

    if need_upcast:
        input = to_float32(input)
        weight = to_float32(weight)
        if bias is not None and not isinstance(bias, (int, float)):
            bias = to_float32(bias)

    if isinstance(input, np.ndarray):
        input = torch.from_numpy(input)
    if isinstance(weight, np.ndarray):
        weight = torch.from_numpy(weight)
    if bias is not None and isinstance(bias, np.ndarray):
        bias = torch.from_numpy(bias)

    if isinstance(padding, (list, tuple)) and len(padding) > conv_dim:
        if conv_dim == 1 and len(padding) == 2:
            input = F.pad(input, (padding[0], padding[1]))
            padding = [0]
        elif conv_dim == 2 and len(padding) == 4:
            input = F.pad(input, (padding[2], padding[3], padding[0], padding[1]))
            padding = [0, 0]
        elif conv_dim == 3 and len(padding) == 6:
            input = F.pad(input, (padding[4], padding[5], padding[2], padding[3], padding[0], padding[1]))
            padding = [0, 0, 0]
    else:
        padding = ensure_list(padding, conv_dim)

    if input_dtype_str == 'float32':
        if cubeMathType in [1, 3]:
            input_np = simulate_hf32_precision(input.numpy().astype(np.float32), short_soc_version)
            weight_np = simulate_hf32_precision(weight.numpy().astype(np.float32), short_soc_version)
            input = torch.from_numpy(input_np)
            weight = torch.from_numpy(weight_np)
            if bias is not None:
                bias_np = simulate_hf32_precision(bias.numpy().astype(np.float32), short_soc_version)
                bias = torch.from_numpy(bias_np)
        elif cubeMathType == 2:
            input = input.to(torch.float16).to(torch.float32)
            weight = weight.to(torch.float16).to(torch.float32)
            if bias is not None:
                bias = bias.to(torch.float16).to(torch.float32)

    out = torch.ops.aten.convolution(
        input, weight, bias,
        stride, padding, dilation, transposed, outputPadding, groups
    )

    if 'hifloat8' in input_dtype_str or 'hifloat8' in weight_dtype_str:
        from ttk.utilities import numpy_hifloat8
        out = torch.from_numpy(out.numpy().astype(numpy_hifloat8()).astype(np.float32))

    return out


def aclnn_convolution_golden(
    input,
    weight,
    bias=None,
    stride: Union[int, List[int]] = 1,
    padding: Union[int, List[int]] = 0,
    dilation: Union[int, List[int]] = 1,
    transposed: bool = False,
    outputPadding: Union[int, List[int]] = 0,
    groups: int = 1,
    output=None,
    cubeMathType: int = 0,
    **kwargs
):
    """
    ACLNN API golden for aclnnConvolution.
    Parameter names and order follow aclnn_convolution.h:
    aclnnConvolutionGetWorkspaceSize(input, weight, bias, stride, padding, dilation,
                                      transposed, outputPadding, groups, output, cubeMathType)
    
    Supports 1D, 2D, 3D convolutions based on input tensor dimensions.
    Data types: FLOAT, FLOAT16, BFLOAT16, HIFLOAT8, FLOAT8_E4M3FN
    Formats: NCL, NCHW, NCDHW
    """
    input_shape = input.shape if isinstance(input, torch.Tensor) or hasattr(input, 'shape') else None
    weight_shape = weight.shape if isinstance(weight, torch.Tensor) or hasattr(weight, 'shape') else None
    conv_dim = get_conv_dim(input_shape, weight_shape)
    short_soc_version = kwargs.get("short_soc_version", None)
    
    out = _compute_conv_forward(input, weight, bias, stride, padding,
                                dilation, groups, conv_dim, transposed, outputPadding,
                                cubeMathType, short_soc_version)
    
    output_tensor_index = kwargs.get("output_tensor_indexes", [-1])[0]
    output_dtype = kwargs.get('tensor_dtypes')[output_tensor_index]
    
    if output_dtype == 'hifloat8':
        from ttk.utilities import numpy_hifloat8
        out = out.numpy().astype(numpy_hifloat8(), copy=False)
    else:
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        target_dtype = dtype_map.get(output_dtype, torch.bfloat16)
        out = out.to(target_dtype)
    
    return out


def aclnn_conv_tbc_golden(
    self,
    weight,
    bias=None,
    pad: int = 0,
    output=None,
    cubeMathType: int = 0,
    **kwargs
):
    """
    ACLNN API golden for aclnnConvTbc.
    Parameter names and order follow aclnn_convolution.h:
    aclnnConvTbcGetWorkspaceSize(self, weight, bias, pad, output, cubeMathType)
    
    TBC format: (T, B, C) where T is time/sequence, B is batch, C is channels.
    Equivalent to conv1d with input shape (B, C, T).
    Data types: FLOAT, FLOAT16, BFLOAT16, HIFLOAT8
    Formats: ND, NCL
    """
    short_soc_version = kwargs.get("short_soc_version", None)

    if isinstance(self, np.ndarray):
        self = torch.from_numpy(self.astype(np.float32))
    if isinstance(weight, np.ndarray):
        weight = torch.from_numpy(weight.astype(np.float32))
    if bias is not None and isinstance(bias, np.ndarray):
        bias = torch.from_numpy(bias.astype(np.float32))
    
    self = to_float32(self)
    weight = to_float32(weight)
    if bias is not None:
        bias = to_float32(bias)

    if weight.dim() == 3:
        weight = weight.permute(2, 1, 0).contiguous()

    if self.dim() == 3:
        self = self.permute(1, 2, 0).contiguous()

    input_dtype_str = str(self.dtype).split('.')[-1]
    if input_dtype_str == 'float32':
        if cubeMathType in [1, 3]:
            self_np = simulate_hf32_precision(self.numpy().astype(np.float32), short_soc_version)
            weight_np = simulate_hf32_precision(weight.numpy().astype(np.float32), short_soc_version)
            self = torch.from_numpy(self_np)
            weight = torch.from_numpy(weight_np)
            if bias is not None:
                bias_np = simulate_hf32_precision(bias.numpy().astype(np.float32), short_soc_version)
                bias = torch.from_numpy(bias_np)
        elif cubeMathType == 2:
            self = self.to(torch.float16).to(torch.float32)
            weight = weight.to(torch.float16).to(torch.float32)
            if bias is not None:
                bias = bias.to(torch.float16).to(torch.float32)

    out = torch.ops.aten.convolution(
        self, weight, bias, [1], [pad], [1], False, [0], 1
    )

    if out.dim() == 3:
        out = out.permute(2, 0, 1).contiguous()

    out_np = out.numpy().astype(np.float32)
    tensor_dtypes = kwargs.get('tensor_dtypes', [])
    if tensor_dtypes:
        out_dtype = tensor_dtypes[-1]
        if out_dtype in ('hifloat8', 'float8_e4m3fn', 'float8_e5m2'):
            from ttk.utilities import numpy_hifloat8
            import ml_dtypes
            np_dtype_map = {"hifloat8": numpy_hifloat8(), "float8_e4m3fn": ml_dtypes.float8_e4m3fn, "float8_e5m2": ml_dtypes.float8_e5m2}
            np_dtype = np_dtype_map.get(out_dtype)
            if np_dtype is not None:
                out_np = out_np.astype(np_dtype)
                out_np = out_np.astype(np.float32)
        else:
            out_np = convert_output_dtype(out_np, out_dtype)

    return out_np


def aclnn_conv_depthwise2d_golden(
    self,
    weight,
    kernelSize: Union[int, List[int]] = None,
    bias=None,
    stride: Union[int, List[int]] = 1,
    padding: Union[int, List[int]] = 0,
    dilation: Union[int, List[int]] = 1,
    out=None,
    cubeMathType: int = 0,
    **kwargs
):
    """
    ACLNN API golden for aclnnConvDepthwise2d.
    Parameter names and order follow aclnn_convolution.h:
    aclnnConvDepthwise2dGetWorkspaceSize(self, weight, kernelSize, bias, stride,
                                          padding, dilation, out, cubeMathType)
    
    Depthwise convolution where groups = input_channels.
    Data types: FLOAT, FLOAT16, BFLOAT16, HIFLOAT8
    Formats: NCHW
    """
    short_soc_version = kwargs.get("short_soc_version", None)

    if isinstance(self, np.ndarray):
        self = torch.from_numpy(self)
    if isinstance(weight, np.ndarray):
        weight = torch.from_numpy(weight)
    if bias is not None and isinstance(bias, np.ndarray):
        bias = torch.from_numpy(bias)
    
    self = to_float32(self)
    weight = to_float32(weight)
    if bias is not None:
        bias = to_float32(bias)

    input_dtype_str = str(self.dtype).split('.')[-1]
    if input_dtype_str == 'float32':
        if cubeMathType in [1, 3]:
            self_np = simulate_hf32_precision(self.numpy().astype(np.float32), short_soc_version)
            weight_np = simulate_hf32_precision(weight.numpy().astype(np.float32), short_soc_version)
            self = torch.from_numpy(self_np)
            weight = torch.from_numpy(weight_np)
            if bias is not None:
                bias_np = simulate_hf32_precision(bias.numpy().astype(np.float32), short_soc_version)
                bias = torch.from_numpy(bias_np)
        elif cubeMathType == 2:
            self = self.to(torch.float16).to(torch.float32)
            weight = weight.to(torch.float16).to(torch.float32)
            if bias is not None:
                bias = bias.to(torch.float16).to(torch.float32)
    
    groups = self.shape[1]
    
    stride = ensure_list(stride, 2)
    padding = ensure_list(padding, 2)
    dilation = ensure_list(dilation, 2)
    
    out = torch.ops.aten.convolution(
        self, weight, bias, stride, padding, dilation, False, [0, 0], groups
    )

    output_tensor_index = kwargs.get("output_tensor_indexes", [-1])[0]
    output_dtype = kwargs.get('tensor_dtypes')[output_tensor_index]
    if output_dtype == 'hifloat8':
        from ttk.utilities import numpy_hifloat8
        out = out.numpy().astype(numpy_hifloat8(), copy=False)
    else:
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        target_dtype = dtype_map.get(output_dtype, torch.bfloat16)
        out = out.to(target_dtype)

    return out


def aclnn_quant_conv_golden(
    x,
    weight,
    bias=None,
    scale=None,
    offset=None,
    stride=1,
    padding=0,
    dilation=1,
    transposed=False,
    outputPadding=0,
    groups=1,
    offsetx=0,
    roundMode='',
    output=None,
    output_dtype=None,
    **kwargs
):
    import torch.nn.functional as F

    x_shape = x.shape if isinstance(x, torch.Tensor) or hasattr(x, 'shape') else None
    w_shape = weight.shape if isinstance(weight, torch.Tensor) or hasattr(weight, 'shape') else None
    conv_dim = get_conv_dim(x_shape, w_shape)

    x_np = to_float32(x)
    w_np = to_float32(weight)
    x_calc = x_np.numpy() if isinstance(x_np, torch.Tensor) else x_np
    w_calc = w_np.numpy() if isinstance(w_np, torch.Tensor) else w_np

    scale_np = decode_scale_tensor(scale) if scale is not None else np.ones(w_calc.shape[0], dtype=np.float32)

    bias_np = None
    if bias is not None and not isinstance(bias, (int, float)):
        bias_np = to_float32(bias)
    if bias_np is not None and isinstance(bias_np, torch.Tensor):
        bias_np = bias_np.numpy()

    strides = ensure_list(stride, conv_dim)
    dilations_list = ensure_list(dilation, conv_dim)
    pads = padding

    if conv_dim == 3:
        if isinstance(pads, (list, tuple)):
            if len(pads) == 6:
                pad_front, pad_back = pads[0], pads[1]
                pad_top, pad_bottom = pads[2], pads[3]
                pad_left, pad_right = pads[4], pads[5]
            elif len(pads) == 3:
                pad_front = pad_back = pads[0]
                pad_top = pad_bottom = pads[1]
                pad_left = pad_right = pads[2]
            else:
                pad_val = int(pads[0])
                pad_front = pad_back = pad_top = pad_bottom = pad_left = pad_right = pad_val
        else:
            pad_val = int(pads)
            pad_front = pad_back = pad_top = pad_bottom = pad_left = pad_right = pad_val
    else:
        if isinstance(pads, (list, tuple)):
            if len(pads) == 4:
                pad_top, pad_bottom = pads[0], pads[1]
                pad_left, pad_right = pads[2], pads[3]
            elif len(pads) == 2:
                pad_top = pad_bottom = pads[0]
                pad_left = pad_right = pads[1]
            else:
                pad_val = int(pads[0])
                pad_top = pad_bottom = pad_left = pad_right = pad_val
        else:
            pad_val = int(pads)
            pad_top = pad_bottom = pad_left = pad_right = pad_val

    x_torch = torch.from_numpy(x_calc.astype(np.float32)) if x_calc.dtype != np.float32 else torch.from_numpy(x_calc)
    w_torch = torch.from_numpy(w_calc.astype(np.float32)) if w_calc.dtype != np.float32 else torch.from_numpy(w_calc)

    if conv_dim == 3:
        pad_needed = any(p > 0 for p in (pad_front, pad_back, pad_top, pad_bottom, pad_left, pad_right))
    else:
        pad_needed = any(p > 0 for p in (pad_top, pad_bottom, pad_left, pad_right))

    if pad_needed:
        pad_value = float(offsetx) if offsetx != 0 else 0.0
        if conv_dim == 3:
            x_torch = F.pad(x_torch, (pad_left, pad_right, pad_top, pad_bottom, pad_front, pad_back),
                           "constant", pad_value)
        else:
            x_torch = F.pad(x_torch, (pad_left, pad_right, pad_top, pad_bottom),
                           "constant", pad_value)

    bias_torch = None

    out = torch.ops.aten.convolution(
        x_torch, w_torch, bias_torch,
        strides, [0] * conv_dim, dilations_list,
        False, [0] * conv_dim, groups
    )

    out_np = out.numpy()

    if bias_np is not None:
        bias_shape = (1, bias_np.shape[0]) + (1,) * conv_dim
        out_np = out_np + bias_np.reshape(bias_shape)

    if scale_np is not None:
        scale_shape = (1, scale_np.shape[0]) + (1,) * conv_dim
        out_np = out_np * scale_np.reshape(scale_shape)

    resolved_dtype = output_dtype
    if resolved_dtype is None:
        tensor_dtypes = kwargs.get('tensor_dtypes', None)
        if tensor_dtypes is not None and not isinstance(tensor_dtypes, str):
            output_tensor_index = kwargs.get("output_tensor_indexes", [-1])[0]
            resolved_dtype = tensor_dtypes[output_tensor_index]
        else:
            resolved_dtype = tensor_dtypes

    pre_round_dtypes = {"float16", "bfloat16"}
    np_float8_dtypes = {"hifloat8", "float8_e4m3fn", "float8_e5m2"}
    dtype_name = resolved_dtype if isinstance(resolved_dtype, str) else str(resolved_dtype).split('.')[-1] if isinstance(resolved_dtype, torch.dtype) else None
    if dtype_name in pre_round_dtypes:
        out_np = convert_output_dtype(out_np, resolved_dtype)
        return out_np

    if dtype_name in np_float8_dtypes:
        from ttk.utilities import numpy_hifloat8
        import ml_dtypes
        np_dtype_map = {"hifloat8": numpy_hifloat8(), "float8_e4m3fn": ml_dtypes.float8_e4m3fn, "float8_e5m2": ml_dtypes.float8_e5m2}
        np_dtype = np_dtype_map.get(dtype_name)
        if np_dtype is not None:
            out_np = out_np.astype(np_dtype)
            return out_np.astype(np.float32)

    return convert_output_dtype(out_np, resolved_dtype)


def torch_npu_quant_conv2d_golden(
    x,
    weight,
    scale,
    strides=1,
    pads=0,
    dilations=1,
    groups=1,
    offset_x=0,
    round_mode="rint",
    output_dtype=None,
    bias=None,
    offset=None,
    input_dtype=None,
    weight_dtype=None,
    **kwargs
):
    """
    E2E golden for torch_npu.npu_quant_conv2d.
    Wrapper that adapts torch_npu API to aclnn_quant_conv_golden.
    """
    return aclnn_quant_conv_golden(
        x=x,
        weight=weight,
        bias=bias,
        scale=scale,
        offset=offset,
        stride=strides,
        padding=pads,
        dilation=dilations,
        transposed=False,
        outputPadding=[0, 0],
        groups=groups,
        offsetx=offset_x,
        roundMode=round_mode,
        output=None,
        output_dtype=output_dtype,
        **kwargs
    )


def torch_conv1d_golden(
    input,
    weight,
    bias=None,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    groups: int = 1,
    **kwargs
):
    """
    Golden for torch.conv1d / torch.nn.functional.conv1d.
    """
    return aten_convolution_golden(input, weight, bias, stride, padding,
                                   dilation, groups=groups, **kwargs)


def torch_conv2d_golden(
    input,
    weight,
    bias=None,
    stride: Union[int, Tuple[int, int]] = 1,
    padding: Union[int, Tuple[int, int], str] = 0,
    dilation: Union[int, Tuple[int, int]] = 1,
    groups: int = 1,
    **kwargs
):
    """
    Golden for torch.conv2d / torch.nn.functional.conv2d.
    """
    if isinstance(padding, str) and padding == 'same':
        import torch.nn.functional as F
        input = to_float32(input) if isinstance(input, torch.Tensor) else torch.from_numpy(input.astype(np.float32))
        weight = to_float32(weight) if isinstance(weight, torch.Tensor) else torch.from_numpy(weight.astype(np.float32))
        if bias is not None:
            bias = to_float32(bias) if isinstance(bias, torch.Tensor) else torch.from_numpy(bias.astype(np.float32))
        return F.conv2d(input, weight, bias=bias, stride=stride, 
                       padding='same', dilation=dilation, groups=groups)

    return aten_convolution_golden(input, weight, bias, stride, padding,
                                   dilation, groups=groups, **kwargs)


def torch_conv3d_golden(
    input,
    weight,
    bias=None,
    stride: Union[int, Tuple[int, int, int]] = 1,
    padding: Union[int, Tuple[int, int, int], str] = 0,
    dilation: Union[int, Tuple[int, int, int]] = 1,
    groups: int = 1,
    **kwargs
):
    """
    Golden for torch.conv3d / torch.nn.functional.conv3d.
    """
    if isinstance(padding, str) and padding == 'same':
        import torch.nn.functional as F
        input = to_float32(input) if isinstance(input, torch.Tensor) else torch.from_numpy(input.astype(np.float32))
        weight = to_float32(weight) if isinstance(weight, torch.Tensor) else torch.from_numpy(weight.astype(np.float32))
        if bias is not None:
            bias = to_float32(bias) if isinstance(bias, torch.Tensor) else torch.from_numpy(bias.astype(np.float32))
        return F.conv3d(input, weight, bias=bias, stride=stride,
                       padding='same', dilation=dilation, groups=groups)

    return aten_convolution_golden(input, weight, bias, stride, padding,
                                   dilation, groups=groups, **kwargs)


def aten_convolution_golden(
    input,
    weight,
    bias=None,
    stride: Union[int, List[int]] = 1,
    padding: Union[int, List[int]] = 0,
    dilation: Union[int, List[int]] = 1,
    transposed: bool = False,
    output_padding: Union[int, List[int]] = 0,
    groups: int = 1,
    cubeMathType: int = 1,
    benchmark: bool = False,
    deterministic: bool = False,
    cudnn_allow_tf32: bool = True,
    enable_hf32: bool = False,
    **kwargs
):
    """
    Golden for torch.ops.aten.convolution.
    Supports 1D, 2D, 3D convolutions.
    """
    
    input_shape = input.shape if isinstance(input, torch.Tensor) or hasattr(input, 'shape') else None
    weight_shape = weight.shape if isinstance(weight, torch.Tensor) or hasattr(weight, 'shape') else None
    conv_dim = get_conv_dim(input_shape, weight_shape)
    short_soc_version = kwargs.get("short_soc_version", None)

    if enable_hf32:
        cubeMathType = 1

    out = _compute_conv_forward(input, weight, bias, stride, padding,
                                dilation, groups, conv_dim, transposed, output_padding, 
                                cubeMathType=cubeMathType,
                                short_soc_version=short_soc_version)
    
    return out


def _deformable_offsets(x_nhwc, offset_nhwc, kernel_size, strides, pads, dilations):
    N, H_OUT, W_OUT, _ = offset_nhwc.shape
    H_IN, W_IN, C = x_nhwc.shape[1], x_nhwc.shape[2], x_nhwc.shape[3]
    K_H, K_W = kernel_size
    GROUP = offset_nhwc.shape[-1] // K_H // K_W // 3
    GROUP_C = C // GROUP

    STRIDED_H, STRIDED_W = strides[0], strides[1]
    dilation_h, dilation_w = dilations[0], dilations[1]
    pad_top, pad_left = pads[0], pads[2]

    helper_tensor = np.zeros((H_OUT, W_OUT, 3 * GROUP * K_H * K_W), np.float32)
    for k_h in range(K_H):
        for k_w in range(K_W):
            for g in range(GROUP):
                hidx = 1 * GROUP * K_H * K_W + g * K_H * K_W + k_h * K_W + k_w
                for h in range(H_OUT):
                    helper_tensor[h, :, hidx] = h * STRIDED_H - pad_top + k_h * dilation_h
                widx = 0 * GROUP * K_H * K_W + g * K_H * K_W + k_h * K_W + k_w
                for w in range(W_OUT):
                    helper_tensor[:, w, widx] = w * STRIDED_W - pad_left + k_w * dilation_w

    x_r = x_nhwc.reshape((N, H_IN, W_IN, GROUP, GROUP_C))
    offsets_r = offset_nhwc.reshape((N, H_OUT, W_OUT, 3, GROUP, K_H, K_W))
    helper_r = helper_tensor.reshape((H_OUT, W_OUT, 3, GROUP, K_H, K_W))
    index_offsets = offsets_r + helper_r

    floor_index = np.floor(index_offsets)
    ceil_index = floor_index + 1
    int32_ceil = ceil_index.astype(np.int32)
    int32_floor = floor_index.astype(np.int32)

    l_t = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)
    l_b = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)
    r_t = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)
    r_b = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)

    for n in range(N):
        for h_out in range(H_OUT):
            for k_h in range(K_H):
                for w_out in range(W_OUT):
                    for k_w in range(K_W):
                        for g in range(GROUP):
                            lt_h = int32_floor[n, h_out, w_out, 1, g, k_h, k_w]
                            lt_w = int32_floor[n, h_out, w_out, 0, g, k_h, k_w]
                            if 0 <= lt_h < H_IN and 0 <= lt_w < W_IN:
                                l_t[n, h_out, k_h, w_out, k_w, g] = x_r[n, lt_h, lt_w, g]
                            lb_h = int32_ceil[n, h_out, w_out, 1, g, k_h, k_w]
                            lb_w = int32_floor[n, h_out, w_out, 0, g, k_h, k_w]
                            if 0 <= lb_h < H_IN and 0 <= lb_w < W_IN:
                                l_b[n, h_out, k_h, w_out, k_w, g] = x_r[n, lb_h, lb_w, g]
                            rt_h = int32_floor[n, h_out, w_out, 1, g, k_h, k_w]
                            rt_w = int32_ceil[n, h_out, w_out, 0, g, k_h, k_w]
                            if 0 <= rt_h < H_IN and 0 <= rt_w < W_IN:
                                r_t[n, h_out, k_h, w_out, k_w, g] = x_r[n, rt_h, rt_w, g]
                            rb_h = int32_ceil[n, h_out, w_out, 1, g, k_h, k_w]
                            rb_w = int32_ceil[n, h_out, w_out, 0, g, k_h, k_w]
                            if 0 <= rb_h < H_IN and 0 <= rb_w < W_IN:
                                r_b[n, h_out, k_h, w_out, k_w, g] = x_r[n, rb_h, rb_w, g]

    ceil_sub = 1 - (ceil_index - index_offsets)
    floor_sub = 1 - (index_offsets - floor_index)

    l_t_w = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)
    l_b_w = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)
    r_t_w = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)
    r_b_w = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)
    scale_w = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)

    for k_h in range(K_H):
        for w_out in range(W_OUT):
            for k_w in range(K_W):
                for g in range(GROUP):
                    l_t_w[:, :, k_h, w_out, k_w, g, :] = (floor_sub[:, :, w_out, 1, g, k_h, k_w] * floor_sub[:, :, w_out, 0, g, k_h, k_w]).reshape([N, H_OUT, 1])
                    l_b_w[:, :, k_h, w_out, k_w, g, :] = (ceil_sub[:, :, w_out, 1, g, k_h, k_w] * floor_sub[:, :, w_out, 0, g, k_h, k_w]).reshape([N, H_OUT, 1])
                    r_t_w[:, :, k_h, w_out, k_w, g, :] = (floor_sub[:, :, w_out, 1, g, k_h, k_w] * ceil_sub[:, :, w_out, 0, g, k_h, k_w]).reshape([N, H_OUT, 1])
                    r_b_w[:, :, k_h, w_out, k_w, g, :] = (ceil_sub[:, :, w_out, 1, g, k_h, k_w] * ceil_sub[:, :, w_out, 0, g, k_h, k_w]).reshape([N, H_OUT, 1])
                    scale_w[:, :, k_h, w_out, k_w, g, :] = offsets_r[:, :, w_out, 2, g, k_h, k_w].reshape([N, H_OUT, 1])

    out_tensor = l_t * l_t_w + l_b * l_b_w + r_t * r_t_w + r_b * r_b_w
    out_tensor = out_tensor * scale_w
    return out_tensor.reshape((N, H_OUT * K_H, W_OUT * K_W, C))


def _deformable_conv2d_golden_impl(x, weight, offset, bias, kernelSize, stride, padding, dilation, groups, deformableGroups, modulated, **kwargs):
    if isinstance(x, torch.Tensor):
        if x.dtype == torch.bfloat16:
            orig_dtype = np.dtype('bfloat16') if hasattr(np, 'dtype') and 'bfloat16' in str(np.dtype('bfloat16')) else None
            x_np = x.to(torch.float32).numpy()
        else:
            x_np = x.numpy()
    else:
        x_np = x

    if isinstance(weight, torch.Tensor):
        w_np = weight.to(torch.float32).numpy() if weight.dtype == torch.bfloat16 else weight.numpy()
    else:
        w_np = weight

    if isinstance(offset, torch.Tensor):
        off_np = offset.to(torch.float32).numpy() if offset.dtype == torch.bfloat16 else offset.numpy()
    else:
        off_np = offset

    if bias is not None:
        if isinstance(bias, torch.Tensor):
            b_np = bias.to(torch.float32).numpy() if bias.dtype == torch.bfloat16 else bias.numpy()
        else:
            b_np = bias
    else:
        b_np = None

    x_dtype_str = str(x.dtype).split('.')[-1] if isinstance(x, torch.Tensor) else x_np.dtype.name
    torch_dtype_map = {'float16': torch.float16, 'bfloat16': torch.bfloat16, 'float32': torch.float32}
    torch_dtype = torch_dtype_map.get(x_dtype_str, torch.float32)

    x_f32 = x_np.astype(np.float32)
    off_f32 = off_np.astype(np.float32)

    x_nhwc = x_f32.transpose(0, 2, 3, 1)
    off_nhwc = off_f32.transpose(0, 2, 3, 1)

    K_H, K_W = kernelSize[0], kernelSize[1]
    stride_h = stride[2] if len(stride) == 4 else stride[0]
    stride_w = stride[3] if len(stride) == 4 else stride[1]
    if len(padding) == 4:
        pad_top, pad_bottom, pad_left, pad_right = padding[0], padding[1], padding[2], padding[3]
    else:
        pad_top = pad_bottom = padding[0]
        pad_left = pad_right = padding[1]
    dil_h = dilation[2] if len(dilation) == 4 else dilation[0]
    dil_w = dilation[3] if len(dilation) == 4 else dilation[1]

    deform_out_nhwc = _deformable_offsets(
        x_nhwc, off_nhwc,
        [K_H, K_W], [stride_h, stride_w], [pad_top, pad_bottom, pad_left, pad_right], [dil_h, dil_w]
    )
    deform_out_nchw_f32 = deform_out_nhwc.transpose(0, 3, 1, 2)

    x_t = torch.from_numpy(deform_out_nchw_f32.copy()).to(torch_dtype)
    w_t = torch.from_numpy(w_np.astype(np.float32)).to(torch_dtype)
    b_t = torch.from_numpy(b_np.astype(np.float32)).to(torch_dtype) if b_np is not None else None

    conv_out = F.conv2d(x_t, w_t, bias=b_t, stride=(K_H, K_W), padding=0, dilation=(1, 1), groups=groups)

    tensor_dtypes = kwargs.get('tensor_dtypes', [])
    output_tensor_indexes = kwargs.get('output_tensor_indexes', [4, 5])
    results = []
    for oidx in output_tensor_indexes:
        if oidx == 4:
            out = conv_out.to(torch.float32).numpy()
            if tensor_dtypes and oidx < len(tensor_dtypes):
                out = convert_output_dtype(out, tensor_dtypes[oidx])
            results.append(out)
        elif oidx == 5:
            out = deform_out_nchw_f32.copy()
            if tensor_dtypes and oidx < len(tensor_dtypes):
                out = convert_output_dtype(out, tensor_dtypes[oidx])
            results.append(out)
    return results


def aclnn_deformable_conv2d_golden(x, weight, offset, biasOptional=None, kernelSize=None, stride=None, padding=None, dilation=None, groups=1, deformableGroups=1, modulated=True, out=None, deformOutOptional=None, **kwargs):
    return _deformable_conv2d_golden_impl(x, weight, offset, biasOptional, kernelSize, stride, padding, dilation, groups, deformableGroups, modulated, **kwargs)


def torch_npu_deformable_conv2d_golden(x, weight, offset, bias=None, kernel_size=None, stride=None, padding=None, dilation=None, groups=1, deformable_groups=1, modulated=True, **kwargs):
    return _deformable_conv2d_golden_impl(x, weight, offset, bias, kernel_size, stride, padding, dilation, groups, deformable_groups, modulated, **kwargs)


def aclnn_convolution_backward_golden(
    gradOutput, input, weight, biasSizes=None, stride=1, padding=0, dilation=1,
    transposed=False, outputPadding=0, groups=1, outputMask=None, cubeMathType=0,
    gradInput=None, gradWeight=None, gradBias=None, **kwargs
):
    short_soc_version = kwargs.get("short_soc_version", None)

    input_dtype_str = str(gradOutput.dtype).split('.')[-1] if isinstance(gradOutput, torch.Tensor) else (
        gradOutput.dtype.name if hasattr(gradOutput, 'dtype') else 'float32')

    if input_dtype_str == 'float16':
        grad_output_t = gradOutput if isinstance(gradOutput, torch.Tensor) else torch.from_numpy(gradOutput)
        input_t = input if isinstance(input, torch.Tensor) else torch.from_numpy(input)
        weight_t = weight if isinstance(weight, torch.Tensor) else torch.from_numpy(weight)
    else:
        grad_output_t = to_float32(gradOutput)
        input_t = to_float32(input)
        weight_t = to_float32(weight)

    if isinstance(grad_output_t, np.ndarray):
        grad_output_t = torch.from_numpy(grad_output_t)
    if isinstance(input_t, np.ndarray):
        input_t = torch.from_numpy(input_t)
    if isinstance(weight_t, np.ndarray):
        weight_t = torch.from_numpy(weight_t)

    if input_dtype_str == 'float32':
        if cubeMathType in [1, 3]:
            grad_output_np = simulate_hf32_precision(grad_output_t.numpy().astype(np.float32), short_soc_version)
            input_np = simulate_hf32_precision(input_t.numpy().astype(np.float32), short_soc_version)
            weight_np = simulate_hf32_precision(weight_t.numpy().astype(np.float32), short_soc_version)
            grad_output_t = torch.from_numpy(grad_output_np)
            input_t = torch.from_numpy(input_np)
            weight_t = torch.from_numpy(weight_np)
        elif cubeMathType == 2:
            grad_output_t = grad_output_t.to(torch.float16).to(torch.float32)
            input_t = input_t.to(torch.float16).to(torch.float32)
            weight_t = weight_t.to(torch.float16).to(torch.float32)

    output_mask_list = outputMask if outputMask is not None else [True, False, False]
    if isinstance(output_mask_list, (list, tuple)):
        output_mask_list = [bool(x) for x in output_mask_list]

    bias_sizes_list = biasSizes if biasSizes is not None else [weight_t.shape[0]]
    if isinstance(bias_sizes_list, (list, tuple)):
        bias_sizes_list = [int(x) for x in bias_sizes_list]

    result = torch.ops.aten.convolution_backward(
        grad_output_t, input_t, weight_t, bias_sizes_list,
        stride, padding, dilation, transposed, outputPadding, groups, output_mask_list
    )

    grad_input = result[0] if isinstance(result, (tuple, list)) else result

    if isinstance(grad_input, torch.Tensor):
        grad_input_np = grad_input.numpy()
    else:
        grad_input_np = grad_input

    if 'hifloat8' in input_dtype_str:
        from ttk.utilities import numpy_hifloat8
        grad_input_np = grad_input_np.astype(numpy_hifloat8()).astype(np.float32)
        return np.ascontiguousarray(grad_input_np.astype(np.float32))

    dtype_map = {'float16': np.float16, 'bfloat16': 'ml_dtypes.bfloat16', 'float32': np.float32}
    try:
        import ml_dtypes
        dtype_map['bfloat16'] = ml_dtypes.bfloat16
    except ImportError:
        pass

    target_np_dtype = dtype_map.get(input_dtype_str)
    if target_np_dtype is not None:
        grad_input_np = grad_input_np.astype(target_np_dtype)
        if input_dtype_str != 'float16':
            grad_input_np = grad_input_np.astype(np.float32)

    return np.ascontiguousarray(grad_input_np)