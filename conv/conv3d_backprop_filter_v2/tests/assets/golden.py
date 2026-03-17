#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__golden__ = {
    "kernel": {
        "conv3d_backprop_filter_v2": "conv3d_backprop_filter_v2_golden"
    }
}


BFLOAT16 = np.dtype('bfloat16')


def due_fp16_overflow(data):
    data = np.maximum(data, -65504)
    data = np.minimum(data, 65504)
    return data


def ceil_div(a, b):
    return (a + b - 1) // b


def align(a, b):
    return ceil_div(a, b) * b


def determine_c0(dtype, target_shape):
    if dtype in ['float16', 'bfloat16']:
        return 16
    elif dtype in ['float8_e4m3fn', 'float8_e5m2', 'float4_e2m1', 'float4_e1m2', 'hifloat8']:
        return 32
    else:
        return 16


def is_ascend950(short_soc_version):
    return short_soc_version in ['Ascend950PR', 'Ascend950DT']


def is_atlas_a2_a3(short_soc_version):
    return short_soc_version in ['AtlasA2', 'AtlasA3']


def to_NDC1HWC0(data, ori_format, target_shape):
    ori_shape = data.shape
    if len(ori_shape) != 5:
        raise RuntimeError("to_NDC1HWC0: ori_format must be 5D format")
    
    n_index, d_index, h_index, w_index, c_index = ori_format.index("N"), ori_format.index("D"), ori_format.index("H"), ori_format.index("W"), ori_format.index("C")
    n, d, h, w, c = ori_shape[n_index], ori_shape[d_index], ori_shape[h_index], ori_shape[w_index], ori_shape[c_index]
    
    c0 = determine_c0(data.dtype.name, target_shape)
    c1 = ceil_div(c, c0)
    
    data = data.reshape((n, d, h, w, c1, c0))
    data = data.transpose(n_index, d_index, h_index, w_index, c1, c0)
    
    if c1 * c0 > c:
        num_2_padding_in_c = c1 * c0 - c
        zero_padding_array = np.zeros((n, d, h, w, num_2_padding_in_c), dtype=data.dtype)
        data = np.concatenate((data, zero_padding_array), axis=1)
    
    return data


def convert_input_format(data, src_format, dst_format):
    if src_format == dst_format:
        return data
    
    n, c, d, h, w = src_format.index("N"), src_format.index("C"), src_format.index("D"), src_format.index("H"), src_format.index("W")
    
    if dst_format == "NCDHW":
        return data.transpose((n, c, d, h, w))
    elif dst_format == "NDHWC":
        return data.transpose((n, d, h, w, c))
    else:
        raise ValueError(f"Unsupported destination format: {dst_format}")


def convert_output_format(data, src_format, dst_format):
    if src_format == dst_format:
        return data
    
    if dst_format == "NCDHW":
        return data.transpose((0, 4, 1, 2, 3))
    elif dst_format == "NDHWC":
        return data.transpose((0, 2, 3, 4, 1))
    elif dst_format == "DHWCN":
        return data.transpose((2, 3, 4, 1, 0))
    else:
        raise ValueError(f"Unsupported destination format: {dst_format}")


def check_tf_pad(fmap, out, weight, stride, pad, fmap_format, out_format):
    stride_d, stride_h, stride_w = stride
    fmap_d, fmap_h, fmap_w = fmap[fmap_format.index("D")], fmap[fmap_format.index("H")], fmap[fmap_format.index("W")]
    out_d, out_h, out_w = out[out_format.index("D")], out[out_format.index("H")], out[out_format.index("W")]
    weight_d, weight_h, weight_w, _, _ = weight
    tails_d = fmap_d % stride_d
    tails_h = fmap_h % stride_h
    tails_w = fmap_w % stride_w
    pad_d = max((weight_d - tails_d) if tails_d > 0 else (weight_d - stride_d), 0)
    pad_h = max((weight_h - tails_h) if tails_h > 0 else (weight_h - stride_h), 0)
    pad_w = max((weight_w - tails_w) if tails_w > 0 else (weight_w - stride_w), 0)
    pads_calc = [pad_d // 2, pad_d - pad_d // 2, pad_h // 2, pad_h - pad_h // 2, pad_w // 2, pad_w - pad_w // 2]
    if pad != [0, 0, 0, 0, 0, 0] and pads_calc != pad:
        return False
    else:
        return True


def parse_stride_dilation(stride_or_dilation):
    if isinstance(stride_or_dilation, (list, tuple)):
        if len(stride_or_dilation) == 5:
            return stride_or_dilation[2], stride_or_dilation[3], stride_or_dilation[4]
        elif len(stride_or_dilation) == 3:
            return stride_or_dilation[0], stride_or_dilation[1], stride_or_dilation[2]
        else:
            val = stride_or_dilation[0]
            return val, val, val
    else:
        val = int(stride_or_dilation)
        return val, val, val


def parse_pads(pads):
    if isinstance(pads, (list, tuple)):
        if len(pads) == 6:
            return pads[0], pads[1], pads[2], pads[3], pads[4], pads[5]
        elif len(pads) == 3:
            return pads[0], pads[0], pads[1], pads[1], pads[2], pads[2]
        else:
            val = pads[0]
            return val, val, val, val, val, val
    else:
        val = int(pads)
        return val, val, val, val, val, val


def conv3d_backprop_filter_v2_golden(x, out_backprop,
                                      filter_size=None, strides=None, pads=None, dilations=None, groups=1,
                                      **kwargs):
    x_dtype = x.dtype
    out_backprop_dtype = out_backprop.dtype
    
    supported_input_dtypes = ['float16', 'float32', 'bfloat16']
    if x_dtype.name not in supported_input_dtypes:
        raise ValueError(f"Unsupported input dtype: {x_dtype.name}. Supported: {supported_input_dtypes}")
    if out_backprop_dtype.name not in supported_input_dtypes:
        raise ValueError(f"Unsupported out_backprop dtype: {out_backprop_dtype.name}. Supported: {supported_input_dtypes}")
    
    calc_dtype = np.float64 if x_dtype.name == 'float32' else np.float32
    
    x = x.astype(calc_dtype)
    out_backprop = out_backprop.astype(calc_dtype)
    
    input_format = kwargs.get('input_formats', ['NDHWC'])[0]
    supported_input_formats = ['NDHWC', 'NCDHW']
    if input_format not in supported_input_formats:
        raise ValueError(f"Unsupported input format: {input_format}. Supported: {supported_input_formats}")
    
    if strides is None:
        strides = [1, 1, 1]
    if dilations is None:
        dilations = [1, 1, 1]
    if pads is None:
        pads = [0, 0, 0, 0, 0, 0]
    
    stride_d, stride_h, stride_w = parse_stride_dilation(strides)
    dilation_d, dilation_h, dilation_w = parse_stride_dilation(dilations)
    pad_d_front, pad_d_back, pad_top, pad_bottom, pad_left, pad_right = parse_pads(pads)
    
    if filter_size is not None:
        if len(filter_size) == 5:
            if input_format == "NCDHW":
                filter_n, filter_c, filter_d, filter_h, filter_w = filter_size
            else:
                filter_n, filter_d, filter_h, filter_w, filter_c = filter_size
        else:
            if input_format == "NCDHW":
                filter_n = out_backprop.shape[1]
                filter_c = x.shape[1] // groups
            else:
                filter_n = out_backprop.shape[4]
                filter_c = x.shape[4] // groups
            filter_d = filter_h = filter_w = 3
    else:
        if input_format == "NCDHW":
            filter_n = out_backprop.shape[1]
            filter_c = x.shape[1] // groups
        else:
            filter_n = out_backprop.shape[4]
            filter_c = x.shape[4] // groups
        filter_d = filter_h = filter_w = 3
    
    padding_torch = [min(pad_d_front, pad_d_back), min(pad_top, pad_bottom), min(pad_left, pad_right)]
    zero_pad = list(head - behind for head, behind in zip(pads[1::2], pads[::2]))
    zero_pad_d, zero_pad_h, zero_pad_w = zero_pad
    
    is_tf_golden = (groups == 1 and dilation_d == 1 and dilation_h == 1 and dilation_w == 1 and
                    check_tf_pad(list(x.shape), list(out_backprop.shape),
                                 [filter_d, filter_h, filter_w, filter_c, filter_n],
                                 [stride_d, stride_h, stride_w],
                                 pads, input_format, input_format))
    
    if is_tf_golden:
        x_tf = convert_input_format(x, input_format, "NDHWC").astype(np.float32)
        out_backprop_tf = convert_input_format(out_backprop, input_format, "NDHWC").astype(np.float32)
        
        padding = "VALID" if all(v == 0 for v in pads) else "SAME"
        
        import tensorflow as tf
        tf.compat.v1.disable_eager_execution()
        
        tensor_x = tf.compat.v1.placeholder(x_tf.dtype, shape=x_tf.shape)
        tensor_dy = tf.compat.v1.placeholder(out_backprop_tf.dtype, shape=out_backprop_tf.shape)
        
        tf_dw_result = tf.compat.v1.nn.conv3d_backprop_filter(
            tensor_x,
            [filter_d, filter_h, filter_w, filter_c, filter_n],
            tensor_dy,
            strides=[1, stride_d, stride_h, stride_w, 1],
            padding=padding,
            data_format="NDHWC",
            dilations=[1, 1, 1, 1, 1]
        )
        
        init_op = tf.compat.v1.global_variables_initializer()
        feed_dict = {tensor_x: x_tf, tensor_dy: out_backprop_tf}
        with tf.compat.v1.Session() as sess:
            sess.run(init_op)
            conv_result = sess.run(tf_dw_result, feed_dict=feed_dict)
        
        conv_result = convert_output_format(conv_result, "NDHWC", "NCDHW")
    else:
        import torch
        from torch.autograd import Variable
        
        x_torch = convert_input_format(x, input_format, "NCDHW")
        
        input_pad = np.pad(x_torch, ((0, 0), (0, 0), (0, zero_pad_d), (0, zero_pad_h), (0, zero_pad_w)),
                           'constant', constant_values=(0, 0))
        
        out_backprop_torch = convert_input_format(out_backprop, input_format, "NCDHW")
        
        weight_data = np.random.uniform(-1, 1, (filter_n, filter_c, filter_d, filter_h, filter_w)).astype(np.float32)
        
        input_var = Variable(torch.from_numpy(input_pad.astype(np.float32)), requires_grad=True)
        weight = Variable(torch.from_numpy(weight_data.astype(np.float32)), requires_grad=True)
        
        out = torch.nn.functional.conv3d(
            input_var,
            weight,
            stride=[stride_d, stride_h, stride_w],
            padding=padding_torch,
            dilation=[dilation_d, dilation_h, dilation_w],
            groups=groups,
            bias=None
        )
        
        gradients = torch.from_numpy(out_backprop_torch.astype(np.float32))
        out.backward(gradients, retain_graph=True)
        
        conv_result = weight.grad.detach().numpy()
    
    output_dtype = kwargs.get('output_dtypes', ['float32'])[0]
    supported_output_dtypes = ['float32']
    if output_dtype not in supported_output_dtypes:
        raise ValueError(f"Unsupported output dtype: {output_dtype}. Supported: {supported_output_dtypes}")
    
    if output_dtype == 'float32':
        conv_result = conv_result.astype(np.float32)
    
    output_format = kwargs.get('output_formats', ['NCDHW'])[0]
    supported_output_formats = ['NCDHW', 'NDHWC', 'DHWCN']
    if output_format not in supported_output_formats:
        raise ValueError(f"Unsupported output format: {output_format}. Supported: {supported_output_formats}")
    
    if output_format == "NDC1HWC0":
        target_shape = kwargs.get('stc_outputs', None)
        conv_result = to_NDC1HWC0(conv_result, input_format, target_shape)
    else:
        conv_result = convert_output_format(conv_result, "NCDHW", output_format)
    
    return conv_result
