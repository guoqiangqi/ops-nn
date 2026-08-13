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
    if _is_arch35(kwargs.get("short_soc_version", "")):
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
    """Return True when the target SoC belongs to the arch35 (Ascend950/Ascend350 or Ascend910B/910_93) series."""
    s = str(soc).lower()
    return any(k in s for k in ("ascend950"))


def _parse_pads(pads):
    """Normalize pads to (d_front, d_back, h_top, h_bottom, w_left, w_right)."""
    if len(pads) == 6:
        return tuple(int(p) for p in pads)
    if len(pads) == 3:
        return (int(pads[0]), int(pads[0]), int(pads[1]), int(pads[1]), int(pads[2]), int(pads[2]))
    val = int(pads[0])
    return (val, val, val, val, val, val)


def _norm3(v, data_format):
    """Normalize ksize/strides of length 1/3/5 to [kD, kH, kW]."""
    v = [int(x) for x in v]
    if len(v) == 1:
        return [v[0], v[0], v[0]]
    if len(v) >= 5:  # [N,C,D,H,W] (NCDHW) or [N,D,H,W,C] (NDHWC)
        return [v[2], v[3], v[4]] if data_format == "NCDHW" else [v[1], v[2], v[3]]
    return v[:3]


def _norm6(p):
    """Normalize pads of length 1/3/6 to [dL, dR, hT, hB, wL, wR] (symmetric forms expanded)."""
    p = [int(x) for x in p]
    if len(p) == 6:
        return p
    if len(p) == 3:
        return [p[0], p[0], p[1], p[1], p[2], p[2]]
    val = p[0]
    return [val] * 6


def _same_pad(size, kernel, stride):
    """TF SAME pad for one axis: output=ceil(size/stride); along=max((out-1)*stride+kernel-size,0)."""
    out = (size + stride - 1) // stride
    along = max((out - 1) * stride + kernel - size, 0)
    return along // 2, along - along // 2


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
    arch35 golden for avg_pool3_d_grad.

    Supports 4-dim (no batch) and 5-dim tensors in both NCDHW and NDHWC layouts,
    matching the arch35 tiling which accepts 4/5-dim tensors. ksize/strides accept
    length 1/3/5, pads accept length 1/3/6.

    Padding resolution:
      - symmetric pads (6-value front==back, top==bottom, left==right): torch
        ``torch.ops.aten.avg_pool3d_backward`` (exact).
      - non-symmetric pads: only accepted when they match the TF SAME pad
        formula; in that case use ``tf.raw_ops.AvgPool3DGrad(padding="SAME")``.
        Otherwise raise.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    import torch

    orig_shape = [int(v) for v in orig_input_shape]
    ndim = len(orig_shape)
    k = _norm3(ksize, data_format)
    s = _norm3(strides, data_format)
    p = _norm6(pads)
    kd, kh, kw = k
    sd, sh, sw = s

    if data_format == "NCDHW":
        d, h, w = orig_shape[-3], orig_shape[-2], orig_shape[-1]
    else:  # NDHWC
        if ndim == 5:
            d, h, w = orig_shape[1], orig_shape[2], orig_shape[3]
        else:  # NDHWC 4D: [D,H,W,C]
            d, h, w = orig_shape[0], orig_shape[1], orig_shape[2]

    # --- DEBUG LOG ---
    np_arr = np.asarray(grads)
    import sys as _sys
    print("[GOLDEN-DBG] testcase=%s orig_shape=%s ksize=%s strides=%s pads=%s fmt=%s "
          "ceil=%s cip=%s div=%s ndim=%d d/h/w=%d/%d/%d" % (
              kwargs.get("testcase_name", "?"), orig_shape, k, s, p, data_format,
              ceil_mode, count_include_pad, divisor_override, ndim, d, h, w), file=_sys.stderr)
    print("[GOLDEN-DBG] grads shape=%s dtype=%s inf=%d nan=%d min=%s max=%s" % (
        np_arr.shape, np_arr.dtype, int(np.isinf(np_arr).sum()), int(np.isnan(np_arr).sum()),
        np.nanmin(np_arr) if np_arr.size else "?", np.nanmax(np_arr) if np_arr.size else "?"), file=_sys.stderr)

    # torch.from_numpy cannot take ml_dtypes bfloat16 arrays; lift to float32 for the torch graph.
    grads_f32 = np.asarray(grads, dtype=np.float32)

    is_sym = (p[0] == p[1] and p[2] == p[3] and p[4] == p[5])
    if is_sym:
        # Normalize grads to torch NCDHW 5D layout.
        if data_format == "NCDHW":
            grads_t = torch.from_numpy(grads_f32)
            grads_t = grads_t.unsqueeze(0) if ndim == 4 else grads_t
        else:  # NDHWC
            grads_t = torch.from_numpy(grads_f32)
            grads_t = grads_t.permute(0, 4, 1, 2, 3) if ndim == 5 else \
                grads_t.permute(3, 0, 1, 2).unsqueeze(0)
        n, c = grads_t.shape[0], grads_t.shape[1]
        self_t = torch.zeros((n, c, d, h, w), dtype=torch.float32)
        divisor = None if divisor_override == 0 else int(divisor_override)
        grad_input = torch.ops.aten.avg_pool3d_backward(
            grads_t.to(torch.float32), self_t,
            [kd, kh, kw], [sd, sh, sw], [p[0], p[2], p[4]],
            bool(ceil_mode), bool(count_include_pad), divisor)
        grad_input = grad_input.detach().numpy()
        if data_format == "NDHWC":
            grad_input = np.transpose(grad_input, (0, 2, 3, 4, 1)) if ndim == 5 else \
                grad_input[0].transpose(1, 2, 3, 0)
        else:
            grad_input = grad_input if ndim == 5 else grad_input[0]
        res = grad_input
    else:
        # Non-symmetric pad: only valid if it matches the TF SAME formula.
        same = [_same_pad(d, kd, sd)[0], _same_pad(d, kd, sd)[1],
                _same_pad(h, kh, sh)[0], _same_pad(h, kh, sh)[1],
                _same_pad(w, kw, sw)[0], _same_pad(w, kw, sw)[1]]
        if p != same:
            raise RuntimeError(
                "Non-symmetric pads do not match TF SAME rule; pads=%s SAME=%s" % (p, same))
        import tensorflow as tf
        tf.compat.v1.disable_eager_execution()
        # Normalize to 5D NDHWC (TF internal layout).
        ois = list(orig_shape)
        grads_in = grads
        if ndim == 4:
            ois = [1] + ois
            grads_in = np.expand_dims(grads, 0)
        if data_format == "NCDHW":
            ois = [ois[0], ois[2], ois[3], ois[4], ois[1]]
            grads_in = np.transpose(grads_in, (0, 2, 3, 4, 1))
        # grads dtype -> tf dtype
        np_dtype = grads.dtype
        try:
            from ml_dtypes import bfloat16
            is_bf16 = (np_dtype == bfloat16)
        except ImportError:
            is_bf16 = False
        if is_bf16:
            tf_grad_dtype = tf.bfloat16
        else:
            tf_grad_dtype = tf.float32 if np_dtype == np.float32 else tf.float16
        grads_tensor = tf.compat.v1.placeholder(tf_grad_dtype, shape=grads_in.shape)
        grads_tensor = tf.compat.v1.cast(grads_tensor, tf.float32)
        result = tf.compat.v1.raw_ops.AvgPool3DGrad(
            orig_input_shape=ois,
            grad=grads_tensor,
            ksize=[1, kd, kh, kw, 1],
            strides=[1, sd, sh, sw, 1],
            padding="SAME",
            data_format="NDHWC",
            name="avg_pool3_d_grad_golden",
        )
        result = tf.compat.v1.cast(result, tf_grad_dtype)
        feed_dict = {grads_tensor: np.asarray(grads_in, dtype=np_dtype)}
        init_op = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init_op)
            out = sess.run(result, feed_dict=feed_dict)
        # Back to the operator's layout.
        if data_format == "NCDHW":
            ois5_ncdhw = [orig_shape[0] if ndim == 5 else 1, orig_shape[1] if ndim == 5 else orig_shape[0],
                          orig_shape[2] if ndim == 5 else orig_shape[1],
                          orig_shape[3] if ndim == 5 else orig_shape[2],
                          orig_shape[4] if ndim == 5 else orig_shape[3]]
            res = np.transpose(out, (0, 4, 1, 2, 3)).reshape(ois5_ncdhw)
            if ndim == 4:
                res = res[0]
        else:
            res = out[0] if ndim == 4 else out
        res = np.asarray(res, dtype=np_dtype)

    res = np.asarray(res)
    import sys as _sys
    print("[GOLDEN-DBG] out shape=%s dtype=%s inf=%d nan=%d min=%s max=%s" % (
        res.shape, res.dtype, int(np.isinf(res).sum()), int(np.isnan(res).sum()),
        np.nanmin(res) if res.size else "?", np.nanmax(res) if res.size else "?"), file=_sys.stderr)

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
