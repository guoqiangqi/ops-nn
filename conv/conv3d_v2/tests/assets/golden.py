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

# Control whether to use TensorFlow golden (default: False)
# Set to True to use TensorFlow implementation (same as opstest)
# Set to False to use PyTorch implementation
USE_TENSORFLOW_GOLDEN = False

__golden__ = {
    "kernel": {
        "conv3d_v2": "conv3d_v2_golden"
    }
}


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


def due_fp16_overflow(data):
    """Overflow interception"""
    data = np.maximum(data, -65504)
    data = np.minimum(data, 65504)
    return data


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


def conv3d_v2_golden(x, filter, bias=None, offset_w=None,  # inputs
                     strides=None, pads=None, dilations=None, groups=1,  # attributes
                     data_format="NDHWC", offset_x=0, pad_mode="SPECIFIC",
                     enable_hf32=False,  # optional attributes
                     **kwargs):
    '''
    Kernel golden for conv3d_v2.
    All parameters follow @conv3d_v2_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    '''
    import torch
    import torch.nn.functional as F
    
    x_dtype = x.dtype
    filter_dtype = filter.dtype
    
    # Determine calculation dtype for precision
    calc_dtype = np.float64 if x_dtype.name == 'float32' else np.float32
    calc_dtype_torch = torch.float64 if x_dtype.name == np.float32 else torch.float32

    # Convert to calculation dtype
    x = x.astype(calc_dtype)
    filter = filter.astype(calc_dtype)
    
    # Convert to torch tensors
    x_torch = torch.from_numpy(x)
    filter_torch = torch.from_numpy(filter)
    
    # Handle bias
    if bias is not None:
        bias = bias.astype(calc_dtype)
        bias_torch = torch.from_numpy(bias)
    else:
        bias_torch = None
    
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
    
    # Parse padding
    if len(pads) == 6:
        pad_d_front, pad_d_back, pad_top, pad_bottom, pad_left, pad_right = int(pads[0]), int(pads[1]), int(pads[2]), int(pads[3]), int(pads[4]), int(pads[5])
    elif len(pads) == 3:
        pad_d_front, pad_d_back, pad_top, pad_bottom, pad_left, pad_right = (int(pads[0]), int(pads[0]), int(pads[1]), int(pads[1]), int(pads[2]), int(pads[2]))
    else:
        pad_val = int(pads)
        pad_d_front = pad_d_back = pad_top = pad_bottom = pad_left = pad_right = pad_val
    
    # Get output format and dtype from kwargs
    output_format = kwargs.get('output_format', data_format)
    output_dtype = kwargs.get('output_dtypes')[0]
    short_soc_version = kwargs.get('short_soc_version', '')
    
    # Handle data format
    if data_format == "NCDHW":
        pass
    elif data_format == "NDHWC":
        x_torch = x_torch.permute(0, 4, 1, 2, 3)
        filter_torch = filter_torch.permute(4, 3, 0, 1, 2)
    else:
        raise ValueError("Unsupported data_format: {}".format(data_format))
    
    # Check if we should use TensorFlow or PyTorch
    is_v121_conv3d = (short_soc_version == "Ascend910_96")
    is_tf_golden = (USE_TENSORFLOW_GOLDEN and groups == 1 and dilation_d == 1 and not is_v121_conv3d)
    
    if is_tf_golden:
        # Use TensorFlow implementation (same as opstest)
        import tensorflow as tf
        tf.compat.v1.disable_eager_execution()
        
        # dedx > NDHWC
        dedx_np = x_torch.numpy().astype(np.float32)
        # filter to DHWCN
        filter_np = filter_torch.numpy().astype(np.float32)
        
        if list(pads) == [0, 0, 0, 0, 0, 0]:
            padding = "VALID"
        else:
            padding = "SAME"
        
        tensor_x = tf.compat.v1.placeholder(dedx_np.dtype, shape=dedx_np.shape)
        tensor_filter = tf.compat.v1.placeholder(filter_np.dtype, shape=filter_np.shape)
        tf_conv3d_result = tf.compat.v1.nn.conv3d(tensor_x, tensor_filter, strides=[1, stride_d, stride_h, stride_w, 1],
                                                  padding=padding, data_format=data_format,
                                                  dilations=[1, dilation_d, dilation_h, dilation_w, 1])
        feed_dict = {tensor_x: dedx_np, tensor_filter: filter_np}
        init_op = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init_op)
            out = sess.run(tf_conv3d_result, feed_dict=feed_dict)
        
        # Add bias if needed
        if bias is not None and not is_v121_conv3d:
            bias = bias.astype(np.float32)
            tensor_bias = tf.compat.v1.placeholder(bias.dtype, shape=bias.shape)
            tf_conv3d_result = tf.compat.v1.nn.bias_add(out, tensor_bias)
            feed_dict[tensor_bias] = bias
            init_op = tf.compat.v1.global_variables_initializer()
            with tf.compat.v1.Session() as sess:
                sess.run(init_op)
                out = sess.run(tf_conv3d_result, feed_dict=feed_dict)
                sess.close()
        if data_format == "NDHWC":
            out = out.transpose((0, 2, 3, 4, 1))  # NCDHW

    else:
        # Use PyTorch implementation
        # dedx > NCDHW
        # filter to NCDHW
        dedx_np = x_torch.numpy().astype(np.float32)
        # filter to NCDHW
        filter_np = filter_torch.numpy().astype(np.float32)
        
        input_pad = np.pad(dedx_np, ((0, 0), (0, 0), (0, abs(pads[1] - pads[0])),
                                        (0, abs(pads[3] - pads[2])),
                                        (0, abs(pads[5] - pads[4]))),
                               'constant', constant_values=(0, 0))
        input_torch = torch.from_numpy(input_pad)
        weight_torch = torch.from_numpy(filter_np)
        bias_torch = None
        if bias is not None and is_v121_conv3d:
            bias_torch = torch.from_numpy(bias.astype(np.float32))
        
        stridedhw = [stride_d, stride_h, stride_w]
        dilationdhw = [dilation_d, dilation_h, dilation_w]
        pad_torch = [min(pads[0], pads[1]), min(pads[2], pads[3]), min(pads[4], pads[5])]
        
        # out Shape in Torch is NCDHW
        out = torch.nn.functional.conv3d(input_torch, weight_torch, bias_torch=bias_torch, stride=stridedhw, padding=pad_torch,
                                          dilation=dilationdhw, groups=groups).numpy()

    # Convert output to numpy   
    if output_dtype == "float16":
        out = out.astype(np.float16)
    elif output_dtype == "bfloat16":
        out = out.astype(numpy_bfloat16())
    elif output_dtype == "float8_e4m3fn":
        out = out.astype(numpy_float8_e4m3fn())
    elif output_dtype == "hifloat8":
        out = out.astype(numpy_hifloat8())
    else:
        out = out.astype(np.float32)
    
    # Handle output format conversion if needed
    if output_format == "NDC1HWC0":
        # Convert to NDC1HWC0 format
        target_shape = kwargs.get('stc_outputs', None)
        out = to_NDC1HWC0(out, data_format, target_shape)
    if output_formats == "NDHWC":
        # Convert to NDHWC format
        out = out.transpose((0,2,3,4,1))
    elif output_formats == "DHWCN":
        # Convert to DHWCN format
        out = out.transpose((2,3,4,1,0))
    elif output_formats == "NCDHW":
        out = out.transpose((0,1,2,3,4))
    return out