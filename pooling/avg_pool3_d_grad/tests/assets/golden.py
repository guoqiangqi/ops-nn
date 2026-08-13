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

import numpy as np

__golden__ = {"kernel": {"avg_pool3_d_grad": "avg_pool3_d_grad_golden"}}


def avg_pool3_d_grad_golden(
    orig_input_shape,
    grads,
    *,
    ksize,
    strides,
    pads,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=0,
    data_format="NDHWC",
    **kwargs,
):
    """
    Golden function for avg_pool3_d_grad.
    All the parameters (names and order) follow @avg_pool3_d_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    # NDHWC (4D/5D) or arch35 SoC: use torch-based golden which supports both layouts.
    is_ndhwc = (data_format == "NDHWC" and len(grads.shape) != 6)
    if _is_arch35(kwargs.get("short_soc_version", "")) or is_ndhwc:
        return avg_pool3_d_grad_golden_arch35(
            orig_input_shape,
            grads,
            ksize=ksize,
            strides=strides,
            pads=pads,
            ceil_mode=ceil_mode,
            count_include_pad=count_include_pad,
            divisor_override=divisor_override,
            data_format=data_format,
            **kwargs,
        )

    import tensorflow as tf

    tf.compat.v1.disable_eager_execution()

    if len(grads.shape) != 6:
        raise RuntimeError(
            "avgpool3dgrad testcase golden function supports NDC1HWC0 input only!"
        )
    # Collect shape info
    n_index = data_format.index("N")
    d_index = data_format.index("D")
    h_index = data_format.index("H")
    w_index = data_format.index("W")
    c_index = data_format.index("C")
    stride_h, stride_w, stride_d = strides[h_index], strides[w_index], strides[d_index]
    filter_h, filter_w, filter_d = ksize[h_index], ksize[w_index], ksize[d_index]
    GN, GD, GC, GH, GW, C0 = grads.shape
    IN, ID, IH, IW, IC = (
        orig_input_shape[n_index],
        orig_input_shape[d_index],
        orig_input_shape[h_index],
        orig_input_shape[w_index],
        orig_input_shape[c_index],
    )
    IC = (IC + 15) // 16 * 16
    if all(i == 0 for i in pads):
        padding = "VALID"
    else:
        padding = "SAME"

    # grads to NDHWC
    output_backprop = grads.transpose(0, 1, 3, 4, 2, 5).reshape(GN, GD, GH, GW, GC * C0)
    grads_tensor = tf.compat.v1.placeholder(grads.dtype, shape=output_backprop.shape)
    grads_tensor = tf.compat.v1.cast(grads_tensor, tf.float32)
    res = tf.compat.v1.raw_ops.AvgPool3DGrad(
        orig_input_shape=[GN, ID, IH, IW, GC * C0],
        grad=grads_tensor,
        ksize=[1, filter_d, filter_h, filter_w, 1],
        strides=[1, stride_d, stride_h, stride_w, 1],
        padding=padding,
        data_format="NDHWC",
        name="avg_pool3d_grad",
    )
    res = tf.compat.v1.cast(res, tf.float16)
    feed_dict = {grads_tensor: output_backprop}
    init_op = tf.compat.v1.global_variables_initializer()

    with tf.compat.v1.Session() as sess:
        sess.run(init_op)
        out = sess.run(res, feed_dict=feed_dict)

    res = (
        out.reshape((IN, ID, IH, IW, IC // C0, C0))
        .transpose(0, 1, 4, 2, 3, 5)
        .copy()
        .astype(np.float16)
    )
    return res


def _is_arch35(soc):
    """Return True when the target SoC belongs to the arch35 (Ascend910B/910_93) series."""
    s = str(soc).lower()
    return any(k in s for k in ("ascend910b", "ascend910_93"))


def _parse_pads(pads):
    """Normalize pads to (d_front, d_back, h_top, h_bottom, w_left, w_right)."""
    if len(pads) == 6:
        return tuple(int(p) for p in pads)
    if len(pads) == 3:
        return (int(pads[0]), int(pads[0]), int(pads[1]), int(pads[1]), int(pads[2]), int(pads[2]))
    val = int(pads[0])
    return (val, val, val, val, val, val)


def avg_pool3_d_grad_golden_arch35(
    orig_input_shape,
    grads,
    *,
    ksize,
    strides,
    pads,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=0,
    data_format="NDHWC",
    **kwargs,
):
    """
    arch35 golden for avg_pool3_d_grad (torch based).

    Supports 4-dim (no batch) and 5-dim tensors in both NCDHW and NDHWC layouts,
    matching the arch35 tiling which accepts 4/5-dim tensors.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    import torch
    import torch.nn.functional as F

    orig_shape = [int(v) for v in orig_input_shape]
    ndim = len(orig_shape)

    # Normalize grads to torch NCDHW 5D layout and resolve spatial size.
    if data_format == "NCDHW":
        spatial = (orig_shape[-3], orig_shape[-2], orig_shape[-1])
        if ndim == 5:
            grads_t = torch.from_numpy(grads)  # (N,C,D,H,W)
        else:  # (C,D,H,W) -> (1,C,D,H,W)
            grads_t = torch.from_numpy(grads).unsqueeze(0)
    else:  # NDHWC
        if ndim == 5:
            spatial = (orig_shape[1], orig_shape[2], orig_shape[3])
            grads_t = torch.from_numpy(grads).permute(0, 4, 1, 2, 3)  # (N,D,H,W,C) -> (N,C,D,H,W)
        else:  # (D,H,W,C) -> (1,C,D,H,W)
            spatial = (orig_shape[0], orig_shape[1], orig_shape[2])
            grads_t = torch.from_numpy(grads).permute(3, 0, 1, 2).unsqueeze(0)

    d, h, w = spatial
    kd, kh, kw = int(ksize[0]), int(ksize[1]), int(ksize[2])
    sd, sh, sw = int(strides[0]), int(strides[1]), int(strides[2])
    d_front, d_back, h_top, h_bottom, w_left, w_right = _parse_pads(pads)

    # Split non-symmetric padding: symmetric part feeds torch, extra part applied to input.
    sym_d = min(d_front, d_back)
    ex_d_f, ex_d_b = d_front - sym_d, d_back - sym_d
    sym_h = min(h_top, h_bottom)
    ex_h_t, ex_h_b = h_top - sym_h, h_bottom - sym_h
    sym_w = min(w_left, w_right)
    ex_w_l, ex_w_r = w_left - sym_w, w_right - sym_w

    n, c = grads_t.shape[0], grads_t.shape[1]
    input_t = torch.zeros((n, c, d, h, w), dtype=torch.float32, requires_grad=True)
    padded_input = F.pad(input_t, (ex_w_l, ex_w_r, ex_h_t, ex_h_b, ex_d_f, ex_d_b))

    divisor = None if divisor_override == 0 else int(divisor_override)
    out = F.avg_pool3d(
        padded_input,
        kernel_size=(kd, kh, kw),
        stride=(sd, sh, sw),
        padding=(sym_d, sym_h, sym_w),
        ceil_mode=bool(ceil_mode),
        count_include_pad=bool(count_include_pad),
        divisor_override=divisor,
    )
    out.backward(grads_t.to(torch.float32))
    # padded_input is a non-leaf tensor; its gradient accumulates on the leaf
    # input_t, which already holds the original (un-padded) spatial size.
    grad_input = input_t.grad.detach()

    # Back to the operator's layout.
    if data_format == "NCDHW":
        res = grad_input if ndim == 5 else grad_input[0]
    else:
        res = grad_input.permute(0, 2, 3, 4, 1) if ndim == 5 else grad_input[0].permute(1, 2, 3, 0)

    res = res.numpy()
    out_dtype = str(kwargs.get("output_dtypes", ["float32"])[0]).lower()
    if out_dtype == "float16":
        return res.astype(np.float16)
    if "bfloat16" in out_dtype:
        try:
            from ml_dtypes import bfloat16
            return res.astype(bfloat16)
        except ImportError:
            return res.astype(np.float32)
    return res.astype(np.float32)


# ---------------------------------------------------------------------------
# E2E TestSpec (torch). Merged from avg_pool3_d_grad_graph_spec.py.
# __spec__ is scanned by TestSpecManager; __golden__ above by CustomPluginManager,
# the two loaders are independent, so both can live in this file.
# ---------------------------------------------------------------------------
import torch
import torch.nn as nn

try:
    import cann_ops_nn  # noqa: F401  # ensure torch.ops.cann_ops_nn.avg_pool3_d_grad is registered
except ImportError:
    pass

__spec__ = {
    "torch.ops.aten.avg_pool3d_backward": "AvgPool3DGradTestSpec",
    "torch.ops.cann_ops_nn.avg_pool3_d_grad": "CannOpsNnAvgPool3DGradTestSpec",
}


class AvgPool3DGradTestSpec:
    @staticmethod
    def golden(grad_output, self_tensor, kernel_size, stride, padding, ceil_mode,
               count_include_pad, divisor_override, **kwargs):
        orig_dtype = grad_output.dtype
        out = torch.ops.aten.avg_pool3d_backward(
            grad_output.float(),
            self_tensor.float(),
            kernel_size,
            stride,
            padding,
            ceil_mode,
            count_include_pad,
            divisor_override,
        )
        return [out.to(orig_dtype)]


class CannOpsNnAvgPool3DGradGraph(nn.Module):
    def forward(self, grad_output, self_tensor, kernel_size, stride, padding,
                ceil_mode, count_include_pad, divisor_override):
        return torch.ops.cann_ops_nn.avg_pool3_d_grad(
            grad_output,
            self_tensor,
            list(kernel_size),
            list(stride),
            list(padding),
            ceil_mode,
            count_include_pad,
            divisor_override,
        )


class CannOpsNnAvgPool3DGradTestSpec:
    torch_graph = CannOpsNnAvgPool3DGradGraph

    @staticmethod
    def golden(grad_output, self_tensor, kernel_size, stride, padding, ceil_mode,
               count_include_pad, divisor_override, **kwargs):
        orig_dtype = grad_output.dtype
        out = torch.ops.aten.avg_pool3d_backward(
            grad_output.float(),
            self_tensor.float(),
            kernel_size,
            stride,
            padding,
            ceil_mode,
            count_include_pad,
            divisor_override,
        )
        return [out.to(orig_dtype)]
