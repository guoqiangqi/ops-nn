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
        "conv2d_v2": "conv2d_v2_golden"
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


def conv2d_v2_golden(x, filter, bias=None, offset_w=None,  # inputs
                     strides=None, pads=None, dilations=None, groups=1,  # attributes
                     data_format="NCHW", offset_x=0,  # optional attributes
                     **kwargs):
    '''
    Kernel golden for conv2d_v2.
    All parameters follow @conv2d_v2_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    '''
    x_dtype = x.dtype
    filter_dtype = filter.dtype
    
    # Determine calculation dtype for precision
    calc_dtype = np.float64 if x_dtype.name == 'float32' else np.float32
    
    # Convert to calculation dtype
    x = x.astype(calc_dtype)
    filter = filter.astype(calc_dtype)
    
    # Parse attributes
    if strides is None:
        strides = [1, 1]
    if dilations is None:
        dilations = [1, 1]
    if pads is None:
        pads = [0, 0, 0, 0]
    
    # Parse strides and dilations
    if len(strides) == 4:
        stride_h, stride_w = strides[2], strides[3]
    elif len(strides) == 2:
        stride_h, stride_w = strides[0], strides[1]
    else:
        stride_h, stride_w = int(strides), int(strides)
    
    if len(dilations) == 4:
        dilation_h, dilation_w = dilations[2], dilations[3]
    elif len(dilations) == 2:
        dilation_h, dilation_w = dilations[0], dilations[1]
    else:
        dilation_h, dilation_w = int(dilations), int(dilations)
    
    # Parse padding
    if len(pads) == 4:
        pad_top, pad_bottom, pad_left, pad_right = int(pads[0]), int(pads[1]), int(pads[2]), int(pads[3])
    elif len(pads) == 2:
        pad_top, pad_bottom, pad_left, pad_right = (int(pads[0]), int(pads[0]), int(pads[1]), int(pads[1]))
    else:
        pad_val = int(pads)
        pad_top = pad_bottom = pad_left = pad_right = pad_val
    
    # Get output format and dtype from kwargs
    output_format = kwargs.get('output_format', data_format)
    output_dtype = kwargs.get('output_dtype', x_dtype)
    
    # Determine whether to use PyTorch or TensorFlow
    # Use PyTorch for conv2d_v2 by default (similar to conv2dv2 in source)
    use_pytorch = True
    
    if use_pytorch:
        # Use PyTorch implementation
        import torch
        import torch.nn.functional as F
        
        # Handle data format
        if data_format == "NCHW":
            # Input is NCHW, filter is NCHW (out_channels, in_channels/groups, kernel_h, kernel_w)
            x_torch = torch.from_numpy(x)
            filter_torch = torch.from_numpy(filter)
        elif data_format == "NHWC":
            # Input is NHWC, need to permute to NCHW
            x_torch = torch.from_numpy(x).permute(0, 3, 1, 2)
            # Filter is HWCN (kernel_h, kernel_w, in_channels/groups, out_channels)
            # Need to permute to (out_channels, in_channels/groups, kernel_h, kernel_w)
            filter_torch = torch.from_numpy(filter).permute(3, 2, 0, 1)
        else:
            raise ValueError("Unsupported data_format: {}".format(data_format))
        
        # Handle bias
        if bias is not None:
            bias = bias.astype(calc_dtype)
            bias_torch = torch.from_numpy(bias)
        else:
            bias_torch = None
        
        # Pad input if needed
        torch_pad = (pad_left, pad_right, pad_top, pad_bottom)
        if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
            x_torch = F.pad(x_torch, torch_pad, "constant", offset_x)
        
        # Perform 2D convolution using PyTorch
        y_torch = F.conv2d(
            input=x_torch,
            weight=filter_torch,
            bias=bias_torch,
            stride=(stride_h, stride_w),
            padding=0,
            dilation=(dilation_h, dilation_w),
            groups=groups
        )
        
        # Convert output to numpy
        y_out = y_torch.numpy()
        
        # Convert back to original data format if needed
        if data_format == "NHWC":
            # Output is NCHW, need to permute back to NHWC
            y_out = y_out.transpose(0, 2, 3, 1)
    else:
        # Use TensorFlow implementation
        import tensorflow as tf
        tf.compat.v1.disable_eager_execution()
        
        # Collect shape info
        h_index = data_format.index("H")
        w_index = data_format.index("W")
        
        # Handle data format
        if data_format == "NCHW":
            # Input is NCHW, filter is NCHW
            x_tf = x.transpose(0, 2, 3, 1).astype(np.float32)  # NCHW to NHWC
            Cout, Cin, KH, KW = filter.shape
            filter_tf = filter.transpose(2, 3, 1, 0).astype(np.float32)  # NCHW to HWCN
        elif data_format == "NHWC":
            # Input is NHWC, filter is HWCN
            x_tf = x.astype(np.float32)
            KH, KW, Cin, Cout = filter.shape
            filter_tf = filter.astype(np.float32)
        else:
            raise ValueError("Unsupported data_format: {}".format(data_format))
        
        # Create placeholders
        tensor_x = tf.compat.v1.placeholder(x_tf.dtype, shape=x_tf.shape)
        tensor_filter = tf.compat.v1.placeholder(filter_tf.dtype, shape=filter_tf.shape)
        
        if groups == 1:
            # Single group convolution
            tf_conv2d_result = tf.nn.conv2d(
                tensor_x,
                tensor_filter,
                strides=(stride_h, stride_w),
                padding=((0, 0), (pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                data_format="NHWC",
                dilations=(dilation_h, dilation_w)
            )
            feed_dict = {tensor_x: x_tf, tensor_filter: filter_tf}
            
            if bias is not None:
                bias = bias.astype(np.float32)
                tensor_bias = tf.compat.v1.placeholder(bias.dtype, shape=bias.shape)
                tf_conv2d_result = tf.nn.nn.bias_add(tf_conv2d_result, tensor_bias)
                feed_dict[tensor_bias] = bias
            
            init_op = tf.compat.v1.global_variables_initializer()
            with tf.compat.v1.Session() as sess:
                sess.run(init_op)
                y_out = sess.run(tf_conv2d_result, feed_dict=feed_dict)
        else:
            # Grouped convolution
            Cout_per_group = Cout // groups
            Cin_per_group = Cin // groups
            
            split_data = tf.split(value=tensor_x, num_or_size_splits=groups, axis=3, name="split1")
            split_per_group_conv = []
            split_group_index = 0
            
            for data in split_data:
                filter_per_group = filter_tf[:, :, 
                                          0:Cin_per_group,
                                          split_group_index * Cout_per_group:(split_group_index + 1) * Cout_per_group]
                
                tf_conv2d_result = tf.nn.conv2d(
                    data,
                    filter_per_group,
                    strides=(stride_h, stride_w),
                    padding=((0, 0), (pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                    data_format=data_format,
                    use_cudnn_on_gpu=False,
                    dilations=(dilation_h, dilation_w)
                )
                
                if bias is not None:
                    bias_split_data = bias[split_group_index * Cout_per_group:(split_group_index + 1) * Cout_per_group]
                    tf_conv2d_result = tf.nn.bias_add(tf_conv2d_result, bias_split_data)
                
                split_group_index += 1
                split_per_group_conv.append(tf_conv2d_result)
            
            output = tf.concat(split_per_group_conv, axis=3, name="concat1")
            init_op = tf.compat.v1.global_variables_initializer()
            feed_dict = {tensor_x: x_tf}
            with tf.compat.v1.Session() as sess:
                sess.run(init_op)
                y_out = sess.run(output, feed_dict=feed_dict)
        
        # Convert back to original data format if needed
        if data_format == "NHWC":
            # Output is NHWC, need to permute back to NCHW
            y_out = y_out.transpose(0, 3, 1, 2)
    
    # Get output format and dtype from kwargs
    output_dtype = kwargs.get('output_dtypes')[0]

    # Handle different output dtypes
    if output_dtype == 'float16':
        y_out = due_fp16_overflow(y_out).astype(np.float16)
    elif output_dtype == 'float32':
        y_out = y_out.astype(np.float32)
    elif output_dtype == 'bfloat16':
        y_out = due_fp16_overflow(y_out).astype(numpy_bfloat16())
    elif output_dtype == 'hifloat8':
        y_out = y_out.astype(numpy_hifloat8())
    elif output_dtype == 'float8_e4m3fn':
        y_out = y_out.astype(numpy_float8_e4m3fn())
    else:
        y_out = y_out.astype(output_dtype)

    return y_out
