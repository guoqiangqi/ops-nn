#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to License for details. You may not use this file except in compliance with License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FIT FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__input__ = {
    "kernel": {
        "deformable_conv2d": "deformable_conv2d_input"
    }
}


def deformable_conv2d_input(dtypes=None, shapes=None, params=None, **kwargs):
    '''
    Generate input data for deformable_conv2d operator.
    
    Args:
        dtypes: List of input dtypes, e.g., ['float32', 'float32', 'float32', 'float32']
        shapes: List of input shapes, e.g., [(N, inC, H, W), (outC, inC/groups, kh, kw), ...]
        params: Dict of operator parameters (kernel_size, stride, padding, dilation, groups, deformable_groups, modulated)
        **kwargs: Additional kwargs
    
    Returns:
        List of numpy arrays: [x, weight, offset, bias]
    '''
    np.random.seed(42)
    
    if dtypes is None:
        dtypes = ['float32', 'float32', 'float32', 'float32']
    if params is None:
        params = {
            'kernel_size': [3, 3],
            'stride': [1, 1, 1, 1],
            'padding': [1, 1, 1, 1],
            'dilation': [1, 1, 1, 1],
            'groups': 1,
            'deformable_groups': 1,
            'modulated': True
        }
    
    kernel_size = params.get('kernel_size', [3, 3])
    stride = params.get('stride', [1, 1, 1, 1])
    padding = params.get('padding', [1, 1, 1, 1])
    dilation = params.get('dilation', [1, 1, 1, 1])
    groups = params.get('groups', 1)
    deformable_groups = params.get('deformable_groups', 1)
    modulated = params.get('modulated', True)
    
    kh, kw = kernel_size[0], kernel_size[1]
    stride_h, stride_w = stride[2], stride[3]
    pad_t, pad_b, pad_l, pad_r = padding[0], padding[1], padding[2], padding[3]
    dilation_h, dilation_w = dilation[2], dilation[3]
    
    if shapes is not None and len(shapes) >= 3:
        x_shape = list(shapes[0])
        weight_shape = list(shapes[1])
        bias_shape = list(shapes[3]) if len(shapes) > 3 else None
    else:
        n = np.random.randint(1, 3)
        in_c = np.random.choice([3, 6, 8, 16])
        in_h = np.random.randint(16, 32)
        in_w = np.random.randint(16, 32)
        x_shape = [n, in_c, in_h, in_w]
        
        out_c = np.random.choice([4, 8, 16, 32])
        in_c_per_group = in_c // groups
        if weight_shape is None or len(weight_shape) == 0:
            weight_shape = [out_c, in_c_per_group, kh, kw]
        
        bias_shape = [out_c] if bias_shape is None else bias_shape
    
    n, in_c, in_h, in_w = x_shape
    out_c = weight_shape[0]
    kh, kw = weight_shape[2], weight_shape[3]
    
    out_h = (in_h + pad_t + pad_b - ((kh - 1) * dilation_h + 1)) // stride_h + 1
    out_w = (in_w + pad_l + pad_r - ((kw - 1) * dilation_w + 1)) // stride_w + 1
    
    offset_channels = 3 * deformable_groups * kh * kw if modulated else 2 * deformable_groups * kh * kw
    offset_shape = [n, offset_channels, out_h, out_w]
    
    try:
        x_dtype = np.dtype(dtypes[0])
    except TypeError:
        x_dtype = np.float32
    try:
        weight_dtype = np.dtype(dtypes[1])
    except TypeError:
        weight_dtype = np.float32
    try:
        offset_dtype = np.dtype(dtypes[2])
    except TypeError:
        offset_dtype = np.float32
    try:
        bias_dtype = np.dtype(dtypes[3]) if len(dtypes) > 3 else weight_dtype
    except TypeError:
        bias_dtype = np.float32
    
    x = np.random.randn(*x_shape).astype(x_dtype) * 2
    weight = np.random.randn(*weight_shape).astype(weight_dtype) * 0.1
    offset = np.random.randn(*offset_shape).astype(offset_dtype) * 0.5
    bias = np.random.randn(*bias_shape).astype(bias_dtype) * 0.1 if bias_shape else None
    
    return x, weight, offset, bias


def generate_test_cases(num_cases=5):
    """Generate multiple test cases for deformable_conv2d."""
    test_cases = []
    
    configs = [
        {
            "name": "basic_float32",
            "dtypes": ['float32', 'float32', 'float32', 'float32'],
            "shapes": [(1, 6, 10, 10), (4, 6, 3, 3), None, (4,)],
            "params": {
                'kernel_size': [3, 3],
                'stride': [1, 1, 1, 1],
                'padding': [1, 1, 1, 1],
                'dilation': [1, 1, 1, 1],
                'groups': 1,
                'deformable_groups': 1,
                'modulated': True
            }
        },
        {
            "name": "grouped_float16",
            "dtypes": ['float16', 'float16', 'float16', 'float16'],
            "shapes": [(1, 8, 16, 16), (16, 4, 3, 3), None, (16,)],
            "params": {
                'kernel_size': [3, 3],
                'stride': [1, 1, 1, 1],
                'padding': [0, 0, 0, 0],
                'dilation': [1, 1, 1, 1],
                'groups': 2,
                'deformable_groups': 1,
                'modulated': True
            }
        },
        {
            "name": "stride2_float32",
            "dtypes": ['float32', 'float32', 'float32', 'float32'],
            "shapes": [(1, 3, 32, 32), (6, 3, 3, 3), None, (6,)],
            "params": {
                'kernel_size': [3, 3],
                'stride': [1, 1, 2, 2],
                'padding': [1, 1, 1, 1],
                'dilation': [1, 1, 1, 1],
                'groups': 1,
                'deformable_groups': 1,
                'modulated': True
            }
        },
        {
            "name": "deformable_groups2_float32",
            "dtypes": ['float32', 'float32', 'float32', 'float32'],
            "shapes": [(1, 16, 20, 20), (32, 8, 3, 3), None, (32,)],
            "params": {
                'kernel_size': [3, 3],
                'stride': [1, 1, 1, 1],
                'padding': [1, 1, 1, 1],
                'dilation': [1, 1, 1, 1],
                'groups': 2,
                'deformable_groups': 2,
                'modulated': True
            }
        },
        {
            "name": "large_kernel_bfloat16",
            "dtypes": ['bfloat16', 'bfloat16', 'bfloat16'],
            "shapes": [(2, 4, 8, 8), (8, 2, 5, 5), None],
            "params": {
                'kernel_size': [5, 5],
                'stride': [1, 1, 1, 1],
                'padding': [2, 2, 2, 2],
                'dilation': [1, 1, 1, 1],
                'groups': 1,
                'deformable_groups': 2,
                'modulated': True
            }
        },
    ]
    
    for config in configs:
        x, weight, offset, bias = deformable_conv2d_input(
            dtypes=config['dtypes'],
            shapes=config['shapes'],
            params=config['params']
        )
        test_cases.append({
            'name': config['name'],
            'x': x,
            'weight': weight,
            'offset': offset,
            'bias': bias,
            'params': config['params']
        })
    
    return test_cases


if __name__ == "__main__":
    test_cases = generate_test_cases()
    print(f"Generated {len(test_cases)} test cases:")
    for tc in test_cases:
        print(f"  {tc['name']}:")
        print(f"    x shape: {tc['x'].shape}, dtype: {tc['x'].dtype}")
        print(f"    weight shape: {tc['weight'].shape}, dtype: {tc['weight'].dtype}")
        print(f"    offset shape: {tc['offset'].shape}, dtype: {tc['offset'].dtype}")
        print(f"    bias shape: {tc['bias'].shape if tc['bias'] is not None else None}, dtype: {tc['bias'].dtype if tc['bias'] is not None else None}")
        print(f"    params: {tc['params']}")
