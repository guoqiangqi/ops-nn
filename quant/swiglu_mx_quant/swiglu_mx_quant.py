#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to License for details. You may not use this file except in compliance with License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT. NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""
swiglu_mx_quant golden
"""
import numpy as np
import tbetoolkits
from .registry import register_golden


def swiglu(x, dim=-1):
    """
    SwiGLU activation: split x along dim, compute SiLU(gate) * up
    """
    import torch.nn.functional as F
    x = torch.chunk(x, 2, dim=dim)
    return F.silu(x[0]) * x[1]


@register_golden(["swiglu_mx_quant"])
def swiglu_mx_quant(context: "tbetoolkits.UniversalTestcaseStructure"):
    """
    SwiGLU + MX Quantization fusion operator golden function
    
    Computes:
    1. SwiGLU activation on input x along activate_dim
    2. MX quantization on the result along axis
    3. Returns (y, mxscale) where y is quantized output and mxscale is the scale factor
    """
    import torch
    import torch.nn.functional as F
    from tbetoolkits.utilities import DATA_TYPE_INT_TO_STR, mx_quantize, grouped_mx_quantize
    from tbetoolkits.utilities import numpy_to_torch_tensor, torch_to_numpy_tensor
    
    # Get input parameters
    x = context.input_arrays[0]
    group_index = context.input_arrays[1]
    has_group_index = False
    if group_index is not None:
        has_group_index = True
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
    
    # Convert dst_type enum to string
    dst_type_str = DATA_TYPE_INT_TO_STR[dst_type]
    
    # Step 1: SwiGLU activation
    x_dtype = x.dtype
    if "float16" in str(x_dtype) or "bfloat16" in str(x_dtype):
        x_fp32 = x.astype(np.float32)
    else:
        x_fp32 = x
    
    x_t = numpy_to_torch_tensor(x_fp32)
    
    if swiglu_mode == 0:
        # Left-right split mode
        if activate_left:
            # Swap roles: left half is up, right half is gate
            gate, up = torch.split(x_t, x_t.size(activate_dim) // 2, dim=activate_dim)
            swiglu_result = F.silu(up) * gate
        else:
            # Default: left half is gate, right half is up
            gate, up = torch.split(x_t, x_t.size(activate_dim) // 2, dim=activate_dim)
            swiglu_result = F.silu(gate) * up
    else:
        # Odd-even split mode (variant SwiGLU)
        # x_glu at even positions, x_linear at odd positions
        # This is a simplified implementation; full implementation would use clamp_limit, glu_alpha, glu_bias
        raise NotImplementedError(f"swiglu_mode={swiglu_mode} not yet implemented in golden")
    
    swiglu_result_np = torch_to_numpy_tensor(swiglu_result)
    
    # Convert back to original dtype for quantization
    if "float16" in str(x_dtype):
        swiglu_result_np = swiglu_result_np.astype(np.float16, copy=False)
    elif "bfloat16" in str(x_dtype):
        swiglu_result_np = swiglu_result_np.astype(np.bfloat16, copy=False)
    
    # Step 2: MX quantization
    block_size = 32  # Fixed block size for swiglu_mx_quant
    
    if has_group_index:
        # Grouped MX quantization
        # Handle group_mode: 0=count mode, 1=cumsum mode
        if group_mode == 1:
            # Convert cumsum to count mode
            prev = 0
            group_index_count = []
            for val in group_index:
                group_index_count.append(val - prev)
                prev = val
            group_index = np.array(group_index_count, dtype=group_index.dtype)
        
        ret = grouped_mx_quantize(
            swiglu_result_np,
            group_index,
            mx_ele_dtype=dst_type_str,
            axis=axis,
            block_size=block_size,
            round_mode=round_mode
        )
    else:
        # Standard MX quantization
        ret = mx_quantize(
            swiglu_result_np,
            mx_ele_dtype=dst_type_str,
            axis=axis,
            block_size=block_size,
            round_mode=round_mode,
            scale_alg=scale_alg
        )
    
    # Return (y, mxscale) - quantized data first, then scale
    # Note: mx_quantize and grouped_mx_quantize return (scale, elements)
    # But swiglu_mx_quant expects (y, mxscale) where y is the quantized output
    return ret[1], ret[0]
