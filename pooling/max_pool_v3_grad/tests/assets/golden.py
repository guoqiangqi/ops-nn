#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__golden__ = {
    "kernel": {"max_pool_v3_grad": "max_pool_v3_grad_golden"},
}


def _compute_pooling_output_shape(hi, wi, kh, kw, sh, sw, pad_top, pad_bottom,
                                   pad_left, pad_right, padding_mode, ceil_mode):
    """Compute pooling output H/W dimensions per SE §5.5."""
    if padding_mode == "VALID":
        pad_top = pad_bottom = pad_left = pad_right = 0
        ho = -(-(hi - kh + 1) // sh) if (hi - kh + 1) > 0 else 1
        wo = -(-(wi - kw + 1) // sw) if (wi - kw + 1) > 0 else 1
        ho = max(ho, 1)
        wo = max(wo, 1)
    elif padding_mode == "SAME":
        ho = (hi + sh - 1) // sh
        wo = (wi + sw - 1) // sw
    else:  # CALCULATED
        if ceil_mode:
            ho = (hi - kh + pad_top + pad_bottom + sh - 1) // sh + 1
            wo = (wi - kw + pad_left + pad_right + sw - 1) // sw + 1
        else:
            ho = (hi - kh + pad_top + pad_bottom) // sh + 1
            wo = (wi - kw + pad_left + pad_right) // sw + 1
        ho = max(ho, 1)
        wo = max(wo, 1)
    return ho, wo


def max_pool_v3_grad_golden(orig_input, orig_output, grad, *, ksize, strides,
                            padding_mode="CALCULATED", pads=None,
                            data_format="NCHW", global_pooling=False,
                            ceil_mode=False, **kwargs):
    '''
    Golden function for max_pool_v3_grad.
    All the parameters (names and order) follow @max_pool_v3_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Uses torch.nn.functional.max_pool2d autograd for all padding modes
    (CALCULATED/SAME/VALID), ceil_mode, and global_pooling.
    Asymmetric padding is handled via manual np.pad with -inf.

    Args:
        orig_input: numpy array, forward input (N, C, H, W) or (N, H, W, C)
        orig_output: numpy array, forward output
        grad: numpy array, output gradient
        ksize: list[int], pooling window size [N, C, H, W] or [N, H, W, C]
        strides: list[int], pooling strides
        padding_mode: str, "CALCULATED" / "SAME" / "VALID"
        pads: list[int], [top, bottom, left, right], only for CALCULATED
        data_format: str, "NCHW" / "NHWC"
        global_pooling: bool, global pooling
        ceil_mode: bool, ceil mode

        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor (out_grad), shape = orig_input.shape, dtype = orig_input.dtype
    '''
    if pads is None:
        pads = [0, 0, 0, 0]

    orig_dtype = orig_input.dtype

    # @constraint: empty tensor -> return zeros with orig_input.shape
    if orig_input.size == 0:
        return np.zeros(orig_input.shape, dtype=orig_dtype)

    # @constraint: float16/bfloat16 -> compute in float32 then cast back
    need_cast = orig_dtype.name in ('bfloat16', 'float16')
    if need_cast:
        orig_input = orig_input.astype(np.float32)
        orig_output = orig_output.astype(np.float32)
        grad = grad.astype(np.float32)

    # Determine H/W dim indices based on data_format
    if data_format == "NCHW":
        h_dim, w_dim = 2, 3
        kh, kw = ksize[2], ksize[3]
        sh, sw = strides[2], strides[3]
    else:  # NHWC
        h_dim, w_dim = 1, 2
        kh, kw = ksize[1], ksize[2]
        sh, sw = strides[1], strides[2]

    hi, wi = orig_input.shape[h_dim], orig_input.shape[w_dim]

    # global_pooling: ksize = input H/W, padding_mode = VALID
    if global_pooling:
        kh, kw = hi, wi
        padding_mode = "VALID"

    # Unified PyTorch implementation for all padding modes
    out_grad_np = _golden_pytorch(orig_input, orig_output, grad,
                                   kh, kw, sh, sw, hi, wi,
                                   padding_mode, pads, data_format,
                                   global_pooling, ceil_mode)

    if need_cast:
        out_grad_np = out_grad_np.astype(orig_dtype, copy=False)

    return out_grad_np


def _golden_manual_scatter(orig_input_pt, grad_pt, kh, kw, sh, sw, hi, wi,
                           pad_top, pad_bottom, pad_left, pad_right):
    """Manual gradient computation using argmax scattering (numpy).

    Fallback for cases where PyTorch max_pool2d produces a different output
    shape than expected (e.g., strides > ksize + ceil_mode=True, where
    PyTorch removes windows starting at or beyond the input boundary but
    the Ascend operator retains them).

    Uses grad_pt's H/W as the expected output shape, iterates over each
    output position, finds argmax in the corresponding input window (first
    occurrence for tie-breaking), and scatters the gradient with
    accumulation for overlapping windows.
    """
    N, C, HI, WI = orig_input_pt.shape
    HO = grad_pt.shape[2]
    WO = grad_pt.shape[3]

    # Pad input with -inf (padding region does not participate in max)
    if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
        padded_input = np.pad(orig_input_pt,
                              ((0, 0), (0, 0),
                               (pad_top, pad_bottom),
                               (pad_left, pad_right)),
                              mode='constant', constant_values=-np.inf)
    else:
        padded_input = orig_input_pt.copy()

    padded_H = HI + pad_top + pad_bottom
    padded_W = WI + pad_left + pad_right

    # Initialize padded gradient buffer
    padded_grad = np.zeros_like(padded_input)

    # Pre-compute N/C index grids for vectorized scatter
    n_grid, c_grid = np.meshgrid(np.arange(N), np.arange(C), indexing='ij')

    for oh in range(HO):
        h_start = oh * sh
        h_end = min(h_start + kh, padded_H)
        if h_start >= padded_H:
            continue  # Window entirely beyond padded input

        for ow in range(WO):
            w_start = ow * sw
            w_end = min(w_start + kw, padded_W)
            if w_start >= padded_W:
                continue  # Window entirely beyond padded input

            # Extract window and flatten for argmax
            window = padded_input[:, :, h_start:h_end, w_start:w_end]
            win_h = h_end - h_start
            win_w = w_end - w_start
            window_flat = window.reshape(N, C, win_h * win_w)
            argmax_idx = np.argmax(window_flat, axis=2)  # (N, C), first occurrence

            # Convert flat argmax to 2D coordinates in padded input
            am_h = (argmax_idx // win_w).astype(np.intp)  # (N, C)
            am_w = (argmax_idx % win_w).astype(np.intp)   # (N, C)

            h_scatter = h_start + am_h
            w_scatter = w_start + am_w

            # Scatter with accumulation (overlapping windows may target same position)
            np.add.at(padded_grad, (n_grid, c_grid, h_scatter, w_scatter),
                      grad_pt[:, :, oh, ow])

    # Return padded gradient (caller crops padding uniformly for both paths)
    return padded_grad


def _golden_pytorch(orig_input, orig_output, grad, kh, kw, sh, sw, hi, wi,
                     padding_mode, pads, data_format, global_pooling, ceil_mode):
    """Golden using torch.nn.functional.max_pool2d autograd.

    Handles all padding modes (CALCULATED/SAME/VALID) via manual np.pad
    with -inf for asymmetric padding, ceil_mode, and global_pooling.

    Falls back to manual argmax scattering when PyTorch's output shape
    differs from the expected shape (from grad), which occurs when
    strides > ksize + ceil_mode=True.
    """
    import torch

    # PyTorch fixed NCHW, transpose if NHWC
    if data_format == "NHWC":
        orig_input_pt = np.transpose(orig_input, (0, 3, 1, 2))
        grad_pt = np.transpose(grad, (0, 3, 1, 2))
    else:
        orig_input_pt = orig_input
        grad_pt = grad

    pt_kh, pt_kw = kh, kw
    pt_sh, pt_sw = sh, sw

    # Compute four-direction padding for each mode
    if padding_mode == "CALCULATED":
        pad_top, pad_bottom, pad_left, pad_right = pads
    elif padding_mode == "SAME":
        ho = (hi + sh - 1) // sh
        wo = (wi + sw - 1) // sw
        pad_h = max((ho - 1) * sh + kh - hi, 0)
        pad_w = max((wo - 1) * sw + kw - wi, 0)
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
    else:  # VALID
        pad_top = pad_bottom = pad_left = pad_right = 0

    if global_pooling:
        pt_kh, pt_kw = hi, wi
        pad_top = pad_bottom = pad_left = pad_right = 0

    # Manual asymmetric padding with -inf (padding region not参与max)
    if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
        padded_input = np.pad(orig_input_pt,
                              ((0, 0), (0, 0),
                               (pad_top, pad_bottom),
                               (pad_left, pad_right)),
                              mode='constant', constant_values=-np.inf)
    else:
        padded_input = orig_input_pt

    pt_padding = 0  # Always 0, padding handled manually

    x_tensor = torch.tensor(padded_input.astype(np.float32), requires_grad=True)

    output = torch.nn.functional.max_pool2d(
        x_tensor,
        kernel_size=(pt_kh, pt_kw),
        stride=(pt_sh, pt_sw),
        padding=pt_padding,
        ceil_mode=ceil_mode
    )

    # Expected output H/W from grad (matches orig_output shape per SE §5.5)
    expected_ho = grad_pt.shape[2]
    expected_wo = grad_pt.shape[3]

    if output.shape[2] == expected_ho and output.shape[3] == expected_wo:
        # Shapes match — use PyTorch autograd backward
        grad_tensor = torch.tensor(grad_pt.astype(np.float32))
        output.backward(grad_tensor)
        out_grad_pt = x_tensor.grad.numpy()
    else:
        # Shape mismatch (e.g., strides > ksize + ceil_mode=True):
        # PyTorch removed windows starting at/beyond the input boundary,
        # but the Ascend operator retains them. Fall back to manual
        # argmax scattering using the expected output shape.
        out_grad_pt = _golden_manual_scatter(
            orig_input_pt, grad_pt,
            pt_kh, pt_kw, pt_sh, pt_sw, hi, wi,
            pad_top, pad_bottom, pad_left, pad_right)

    # If manual padding was applied, crop back to original input shape
    if pad_top > 0 or pad_left > 0 or pad_bottom > 0 or pad_right > 0:
        out_grad_pt = out_grad_pt[:, :, pad_top:pad_top + hi, pad_left:pad_left + wi]

    if data_format == "NHWC":
        out_grad_pt = np.transpose(out_grad_pt, (0, 2, 3, 1))

    return out_grad_pt
