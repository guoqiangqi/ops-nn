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


def due_fp16_overflow(data):
    """Overflow interception"""
    data = np.maximum(data, -65504)
    data = np.minimum(data, 65504)
    return data


def numpy_bfloat16():
    try:
        # noinspection PyUnresolvedReferences
        from ml_dtypes import bfloat16
    except ModuleNotFoundError:
        try:
            # noinspection PyUnresolvedReferences
            import tensorflow
            bfloat16 = tensorflow.bfloat16.as_numpy_dtype
        except ModuleNotFoundError:
            raise RuntimeError("ml-dtypes or tensorflow is needed to support bfloat16 dtype!!! "
                               "Please install with `pip3 install ml-dtypes` "
                               "or `pip3 install tensorflow`")
    # some older TF version (v1.15.0) bfp16 needs to convert to fp32 to calculate in numpy
    global BFP16_NEEDS_FP32_FOR_NPY
    if BFP16_NEEDS_FP32_FOR_NPY is None:
        test_array = numpy.array([1, 2, 3], dtype=bfloat16)
        try:
            numpy.max(test_array)
        except TypeError:
            # TypeError: No loop matching the specified signature
            # and casting was found for ufunc maximum
            BFP16_NEEDS_FP32_FOR_NPY = True
        else:
            BFP16_NEEDS_FP32_FOR_NPY = False
    return bfloat16


def numpy_hifloat8():
    try:
        # noinspection PyUnresolvedReferences
        from en_dtypes import hifloat8
        return hifloat8
    except ModuleNotFoundError:
        raise RuntimeError("en_dtypes is needed to support hifloat8 dtype!!! "
                           "Please install with `pip3 install en-dtypes`")
    except ImportError:
        raise RuntimeError("Please upgrade en_dtypes to v0.0.3 at least to support hifloat8 dtype!!! "
                           "Command is `pip3 install --upgrade en-dtypes`")


def numpy_float8_e4m3fn():
    try:
        # noinspection PyUnresolvedReferences
        from ml_dtypes import float8_e4m3fn
        return float8_e4m3fn
    except ModuleNotFoundError:
        raise RuntimeError("ml_dtypes is needed to support float8_e4m3fn dtype!!! "
                           "Please install with `pip3 install ml-dtypes`")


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


def check_tf_pad(fmap, out, weight, stride, pad, fmap_format, out_format):
    '''
    Check if padding is suitable for TensorFlow implementation.
    '''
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


def conv3d_backprop_filter_v2_golden(x, out_backprop,  # inputs
                                      filter_size=None, strides=None, pads=None, dilations=None, groups=1,  # attributes
                                      data_format="NDHWC",  # optional attributes
                                      **kwargs):
    '''
    Kernel golden for conv3d_backprop_filter_v2.
    All parameters follow @conv3d_backprop_filter_v2_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    '''
    x_dtype = x.dtype
    out_backprop_dtype = out_backprop.dtype
    
    # Determine calculation dtype for precision
    calc_dtype = np.float64 if x_dtype.name == 'float32' else np.float32
    calc_dtype_torch = torch.float64 if x_dtype.name == np.float32 else torch.float32

    # Convert to calculation dtype
    x = x.astype(calc_dtype)
    out_backprop = out_backprop.astype(calc_dtype)
    
    # Parse attributes
    if strides is None:
        strides = [1, 1, 1]
    if dilations is None:
        dilations = [1, 1, 1]
    if pads is None:
        pads = [0, 0, 0, 0, 0, 0]
    
    # Parse strides and dilations
    if isinstance(strides, (list, tuple)):
        if len(strides) == 5:
            stride_d, stride_h, stride_w = strides[2], strides[3], strides[4]
        elif len(strides) == 3:
            stride_d, stride_h, stride_w = strides[0], strides[1], strides[2]
        else:
            stride_d = stride_h = stride_w = strides[0]
    else:
        stride_d = stride_h = stride_w = int(strides)

    if isinstance(dilations, (list, tuple)):
        if len(dilations) == 5:
            dilation_d, dilation_h, dilation_w = dilations[2], dilations[3], dilations[4]
        elif len(dilations) == 3:
            dilation_d, dilation_h, dilation_w = dilations[0], dilations[1], dilations[2]
        else:
            dilation_d = dilation_h = dilation_w = dilations[0]
    else:
        dilation_d = dilation_h = dilation_w = int(dilations)
    
    # Parse output_padding
    if isinstance(output_padding, (list, tuple)):
        if len(output_padding) == 5:
            output_padding_d, output_padding_h, output_padding_w = output_padding[2], output_padding[3], output_padding[4]
        elif len(output_padding) == 3:
            output_padding_d, output_padding_h, output_padding_w = output_padding[0], output_padding[1], output_padding[2]
        else:
            output_padding_d = output_padding_h = output_padding_w = output_padding[0]
    else:
        output_padding_d = output_padding_h = output_padding_w = int(output_padding)
    
    # Parse padding
    if len(pads) == 6:
        pad_d_front = int(pads[0])
        pad_d_back = int(pads[1])
        pad_top = int(pads[2])
        pad_bottom = int(pads[3])
        pad_left = int(pads[4])
        pad_right = int(pads[5])
    elif len(pads) == 3:
        pad_d_front = int(pads[0])
        pad_d_back = int(pads[0])
        pad_top = int(pads[1])
        pad_bottom = int(pads[1])
        pad_left = int(pads[2])
        pad_right = int(pads[2])
    else:
        pad_val = int(pads)
        pad_d_front = pad_d_back = pad_top = pad_bottom = pad_left = pad_right = pad_val
    
    # Parse filter_size
    if filter_size is not None:
        if len(filter_size) == 5:
            if data_format == "NCDHW":
                filter_n, filter_c, filter_d, filter_h, filter_w = filter_size
            else:  # NDHWC
                filter_n, filter_d, filter_h, filter_w, filter_c = filter_size
        else:
            # Infer from output shape
            if data_format == "NCDHW":
                filter_n = out_backprop.shape[1]
                filter_c = x.shape[1] // groups
            else:  # NDHWC
                filter_n = out_backprop.shape[4]
                filter_c = x.shape[4] // groups
            filter_d = filter_h = filter_w = 3  # Default kernel size
    else:
        # Infer filter size from input shapes
        if data_format == "NCDHW":
            filter_n = out_backprop.shape[1]
            filter_c = x.shape[1] // groups
        else:  # NDHWC
            filter_n = out_backprop.shape[4]
            filter_c = x.shape[4] // groups
        filter_d = filter_h = filter_w = 3  # Default kernel size
    
    # Get format indices
    d_index, h_index, w_index = data_format.index("D"), data_format.index("H"), data_format.index("W")
    
    # Get input and output formats
    fmap_format = data_format
    out_backprop_format = data_format
    
    # Extract format indices for x and out_backprop
    fmap_n, fmap_d = fmap_format.index("N"), fmap_format.index("D")
    fmap_h, fmap_w, fmap_c = fmap_format.index("H"), fmap_format.index("W"), fmap_format.index("C")
    
    yn_index, yd_index = out_backprop_format.index("N"), out_backprop_format.index("D")
    yh_index, yw_index, yc_index = out_backprop_format.index("H"), out_backprop_format.index("W"), out_backprop_format.index("C")
    
    # Extract filter format indices
    if data_format == "NCDHW":
        w_n, w_c, w_d, w_h, w_w = 0, 1, 2, 3, 4
    else:  # NDHWC
        w_n, w_d, w_h, w_w, w_c = 0, 1, 2, 3, 4
    
    # Compute padding for PyTorch
    padding_torch = [min(pad_d_front, pad_d_back), min(pad_top, pad_bottom), min(pad_left, pad_right)]
    
    # Solve asymmetric padding
    zero_pad = list(head - behind for head, behind in zip(pads[1::2], pads[::2]))
    zero_pad_d, zero_pad_h, zero_pad_w = zero_pad
    
    # Determine whether to use TensorFlow or PyTorch
    is_tf_golden = (groups == 1 and dilation_d == 1 and dilation_h == 1 and dilation_w == 1 and
                    check_tf_pad(list(x.shape), list(out_backprop.shape),
                                 [w_d, w_h, w_w, w_c, w_n],
                                 [strides[d_index], strides[h_index], strides[w_index]],
                                 pads, fmap_format, out_backprop_format))
    
    if is_tf_golden:
        # Use TensorFlow implementation
        import tensorflow as tf
        tf.compat.v1.disable_eager_execution()
        
        # Convert to NDHWC format
        x_tf = np.transpose(x, (fmap_n, fmap_d, fmap_h, fmap_w, fmap_c)).astype(np.float32)
        out_backprop_tf = np.transpose(out_backprop, (yn_index, yd_index, yh_index, yw_index, yc_index)).astype(np.float32)
        
        # Set padding
        padding = "VALID" if all(v == 0 for v in pads) else "SAME"
        
        # Create placeholders
        tensor_x = tf.compat.v1.placeholder(x_tf.dtype, shape=x_tf.shape)
        tensor_dy = tf.compat.v1.placeholder(out_backprop_tf.dtype, shape=out_backprop_tf.shape)
        
        # Build TensorFlow conv3d_backprop_filter graph
        tf_dw_result = tf.compat.v1.nn.conv3d_backprop_filter(
            tensor_x,
            [w_d, w_h, w_w, w_c, w_n],
            tensor_dy,
            strides=[1, strides[d_index], strides[h_index], strides[w_index], 1],
            padding=padding,
            data_format=data_format,
            dilations=[1, dilations[d_index], dilations[h_index], dilations[w_index], 1]
        )
        
        # Initialize and run
        init_op = tf.compat.v1.global_variables_initializer()
        feed_dict = {tensor_x: x_tf, tensor_dy: out_backprop_tf}
        with tf.compat.v1.Session() as sess:
            sess.run(init_op)
            out = sess.run(tf_dw_result, feed_dict=feed_dict)
        
        # Transpose to PyTorch format (NCDHW)
        if data_format == "NDHWC":
            out = out.transpose(0, 4, 1, 2, 3)
    else:
        # Use PyTorch implementation
        import torch
        from torch.autograd import Variable
        
        # Convert to NCDHW format
        x_torch = np.transpose(x, (fmap_n, fmap_c, fmap_d, fmap_h, fmap_w))
        
        # Pad input if needed (asymmetric padding)
        input_pad = np.pad(x_torch, ((0, 0), (0, 0), (0, zero_pad_d), (0, zero_pad_h), (0, zero_pad_w)),
                           'constant', constant_values=(0, 0))
        
        # Convert out_backprop to NCDHW format
        out_backprop_torch = np.transpose(out_backprop, (yn_index, yc_index, yd_index, yh_index, yw_index))
        
        # Create random weight and compute gradient
        weight_data = np.random.uniform(-1, 1, (w_n, w_c, w_d, w_h, w_w)).astype(np.float32)
        
        input_var = Variable(torch.from_numpy(input_pad.astype(np.float32)), requires_grad=True)
        weight = Variable(torch.from_numpy(weight_data.astype(np.float32)), requires_grad=True)
        
        # Compute forward pass
        out = torch.nn.functional.conv3d(
            input_var,
            weight,
            stride=[stride_d, stride_h, stride_w],
            padding=padding_torch,
            dilation=[dilation_d, dilation_h, dilation_w],
            groups=groups,
            bias=None
        )
        
        # Compute backward pass
        gradients = torch.from_numpy(out_backprop_torch.astype(np.float32))
        out.backward(gradients, retain_graph=True)
        
        # Get weight gradient
        conv_result = weight.grad.numpy()
    
    # Get output format and dtype from kwargs
    output_dtype = kwargs.get('output_dtypes')[0]
    output_format = kwargs.get('output_formats')[0]
    
    # Handle different output dtypes
    if output_dtype == 'float16':
        conv_result = due_fp16_overflow(conv_result.numpy()).astype(np.float16)
    elif output_dtype == 'float32':
        conv_result = conv_result.numpy().astype(np.float32)
    elif output_dtype == 'bfloat16':
        conv_result = due_fp16_overflow(conv_result.numpy()).astype(numpy_bfloat16())
    elif output_dtype == 'hifloat8':
        conv_result = conv_result.numpy().astype(numpy_hifloat8())
    elif output_dtype == 'float8_e4m3fn':
        conv_result = conv_result.numpy().astype(numpy_float8_e4m3fn())
    else:
        conv_result = conv_result.numpy().astype(output_dtype)

    # Handle output format conversion
    if output_format == "NDC1HWC0":
        # Convert to NDC1HWC0 format
        target_shape = kwargs.get('stc_outputs', None)
        conv_result = to_NDC1HWC0(conv_result, data_format, target_shape)
    if output_format == "NDHWC":
        # Convert to NDHWC format
        conv_result = conv_result.transpose((0,2,3,4,1))
    elif output_format == "DHWCN":
        # Convert to DHWCN format
        conv_result = conv_result.transpose((2,3,4,1,0))

    return conv_result

