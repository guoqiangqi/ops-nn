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
"""
InplaceUpdate TestSpec (golden.py)

Row-index update (pure data movement, no arithmetic):

    y = x.copy(); y[indices[i]] = v[i]   for i in [0, K)

Reference implementation: tensorflow.raw_ops.InplaceUpdate (exposed as
tf.raw_ops.InplaceUpdate), imported lazily inside the compute core.

Semantics (confirmed by the SIMT kernel op_kernel/arch35/inplace_update_simt.h):
  - Out-of-range indices (negative or >= x.shape[0]) are skipped silently:
    the kernel only writes rows inside [startRow, endRow) subset of [0, N).
    The reference API treats out-of-range indices as undefined, so the
    in-range subset is selected before the reference call.
  - Duplicate indices: the last occurrence wins (the kernel Phase-2 kIdx
    loop and the reference CPU implementation are both sequential).
  - Pure row movement without arithmetic: outputs are bit-exact.

Import discipline: tensorflow/torch are imported inside the functions that
use them; this file may be loaded inside a process that has already
initialized a device runtime. numpy is used at module level.
"""

import numpy as np


def _inplace_update_compute(x, indices, v):
    """Torch compute core for the torch third-party reference.

    Semantics: y = x.clone(); for i in [0, K): if 0 <= indices[i] < N:
    y[indices[i]] = v[i]
    - Out-of-range indices are skipped.
    - Duplicate indices: the last occurrence wins.
    - Pure data movement without arithmetic, so the output is bit-exact.
    """
    import torch

    y = x.clone()
    n = x.shape[0]
    k = indices.shape[0]
    if k == 0 or n == 0:
        return y
    idx = indices.to(torch.long)
    valid = (idx >= 0) & (idx < n)
    pos = torch.arange(k, device=x.device)
    last = torch.full((n,), -1, dtype=torch.long, device=x.device)
    last.scatter_reduce_(0, idx[valid], pos[valid], reduce="amax", include_self=True)
    rows = (last >= 0).nonzero(as_tuple=True)[0]
    if rows.numel() > 0:
        y[rows] = v[last[rows]]
    return y


def _tf_inplace_update(x, indices, v):
    """Reference core: tf.raw_ops.InplaceUpdate on the in-range index subset.

    The reference API updates in place and returns an alias of its input,
    so x is copied first and the caller-owned input is never modified.
    Out-of-range indices are dropped before the call (the operator skips
    them silently), and the filtered index vector is cast to int32 as
    required by the API. Framework tensors (tensorflow/torch) arriving in
    any slot are neutralized to numpy first.
    """
    import tensorflow as tf

    if hasattr(x, "numpy"):
        x = x.numpy()
    if hasattr(indices, "numpy"):
        indices = indices.numpy()
    if hasattr(v, "numpy"):
        v = v.numpy()
    x = np.array(x, copy=True)
    indices = np.asarray(indices)
    v = np.asarray(v)
    n = x.shape[0]
    valid = (indices >= 0) & (indices < n)
    i_valid = indices[valid].astype(np.int32, copy=False)
    v_valid = v[valid]
    y = tf.raw_ops.InplaceUpdate(x=x, i=i_valid, v=v_valid)
    return y.numpy()


class InplaceUpdateTestSpec:
    """One TestSpec shared by Kernel and GEIR.

    Prototype (op_host/inplace_update_def.cpp):
        x (float16/float32, ND), indices (int32, ND), v (float16/float32, ND)
        -> y (float16/float32, ND)
    """

    def golden(x, indices, v, **kwargs):
        """Reference golden: copy x, then overwrite the rows selected by indices with v.

        All the input Tensors are numpy.ndarray.
        **kwargs carries {input,output}_{dtypes,ori_shapes,formats,ori_formats},
        full_soc_version, short_soc_version, testcase_name, golden_mode.
        Returns a list with one output tensor.

        golden_mode contract (delivered by the test framework):
          - raw (default): arrival dtypes are the native ones; pure data
            movement is dtype-preserving, no cast is performed.
          - Promote: float slots have been lifted one step (fp16 -> f32,
            f32 -> f64). An f64 arrival is a lifted native fp32 (reversible),
            so it is computed and returned as fp32; an f32 arrival may come
            from a native fp16 (not reversible) and is returned as-is --
            moved values are exact in either precision.
        """
        golden_mode = kwargs.get("golden_mode")
        if golden_mode == "Promote" and getattr(x, "dtype", None) == np.float64:
            x = x.astype(np.float32)
            v = v.astype(np.float32)
        return [_tf_inplace_update(x, indices, v)]

    class ThirdPartyImpl:
        """Torch third-party provider, executed as an independent remote reference."""

        def __call__(self, x, indices, v, **kwargs):
            return [_inplace_update_compute(x, indices, v)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "binary_equal"},
        "float32": {"standard": "binary_equal"},
    }


class TfInplaceUpdateSpec:
    """TensorFlow InplaceUpdate E2E TestSpec."""

    @staticmethod
    def golden(x, i, v, name=None, **kwargs):
        del name, kwargs
        return [_tf_inplace_update(x, i, v)]

    class ThirdPartyImpl:
        """Torch third-party provider, executed as an independent remote reference."""

        def __call__(self, x, i, v, **kwargs):
            del kwargs
            return [_inplace_update_compute(x, i, v)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "binary_equal"},
        "float32": {"standard": "binary_equal"},
    }


__spec__ = {
    "inplace_update": "InplaceUpdateTestSpec",
    "InplaceUpdate": "InplaceUpdateTestSpec",
    "tf.raw_ops.InplaceUpdate": "TfInplaceUpdateSpec",
}
