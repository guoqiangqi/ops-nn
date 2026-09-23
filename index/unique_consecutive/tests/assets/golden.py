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

__golden__ = {"kernel": {"unique_consecutive": "unique_consecutive_golden"}}


def _resolve_np_dtype(dtypes, index, default):
    """Robustly resolve output_dtypes[index] to a numpy dtype, falling back to default."""
    try:
        d = dtypes[index]
    except (TypeError, IndexError, KeyError):
        return default
    if d is None:
        return default
    try:
        return np.dtype(d)
    except TypeError:
        try:
            return np.dtype(getattr(d, "name", d))
        except Exception:
            return default


def unique_consecutive_golden(
    x, *, return_idx=False, return_counts=False, axis=1000, **kwargs
):
    """CPU golden for UniqueConsecutive (kernel-level TTK plugin).

    Parameter names/order follow @unique_consecutive_def.cpp inputs (x) plus its
    attributes. All input tensors are numpy.ndarray (bfloat16 arrives as ml_dtypes
    bfloat16). Returns [y, idx, count] mapped positionally to output 0/1/2.

    Semantics — flattened consecutive dedup (axis=1000 is the flatten sentinel;
    this operator only supports the flatten mode, see def.cpp / CheckSupport):
      * y     : consecutive-dedup values in input order (non-adjacent repeats stay
                separate groups). y is gathered directly from x by index, so its
                bits/dtype are preserved exactly — never cast large ints to float.
      * idx   : inverse indices. This operator never produces idx (return_idx is
                always False; CheckSupport rejects True). The kernel emits a length-1
                placeholder (CopyOutShape sets idx DIM0=1) and never writes idxGm_.
                TTK pre-fills the output HBM buffer with numpy.ones, so the unwritten
                idx reads back as all-ones -> golden returns ones((1,)) to match.
      * count : per-group element counts when return_counts=True (kernel writes it,
                SHAPE2 DIM0=G); otherwise a length-1 placeholder (SHAPE2 DIM0=1,
                countGm_ unwritten -> ones((1,))), same reasoning as idx.

    Adjacent equality mirrors the kernel's Reg::Compare<CMPMODE::NE>:
      * integer dtypes  -> exact bitwise (numpy native !=, no float promotion);
      * float dtypes    -> IEEE (nan != nan -> True, so adjacent nan become
                           separate groups; -0.0 == +0.0 -> same group).

    Empty input (size == 0): the kernel takes tiling key 666 (CopyOutEmptyShape),
    which sets all three output dims to 0, so golden returns three empty arrays.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name.
    """
    flat = np.asarray(x).reshape(-1)

    out_dtypes = kwargs.get("output_dtypes")
    idx_dtype = _resolve_np_dtype(out_dtypes, 1, np.dtype(np.int64))
    count_dtype = _resolve_np_dtype(out_dtypes, 2, np.dtype(np.int64))

    n = flat.shape[0]

    # Empty input: kernel key 666 CopyOutEmptyShape -> all three outputs dim0 = 0.
    if n == 0:
        return [
            np.empty((0,), dtype=flat.dtype),
            np.empty((0,), dtype=idx_dtype),
            np.empty((0,), dtype=count_dtype),
        ]

    # Consecutive-group start offsets (native-dtype compare: exact for ints,
    # IEEE for floats — matches the kernel's per-type NE comparison).
    if n == 1:
        starts = np.zeros(1, dtype=np.int64)
    else:
        neq = np.asarray(flat[1:] != flat[:-1])
        starts = np.concatenate(([0], np.nonzero(neq)[0] + 1)).astype(np.int64)
    ends = np.concatenate((starts[1:], [n])).astype(np.int64)
    counts = (ends - starts).astype(count_dtype)

    # y: group representatives gathered from x -> bit/dtype exact, no arithmetic.
    y = flat[starts]

    # idx: length-1 placeholder matching the never-written, ones-prefilled buffer.
    idx = np.ones((1,), dtype=idx_dtype)

    if return_counts:
        count = counts
    else:
        # count not produced -> length-1 ones placeholder (same as idx).
        count = np.ones((1,), dtype=count_dtype)

    return [y, idx, count]
