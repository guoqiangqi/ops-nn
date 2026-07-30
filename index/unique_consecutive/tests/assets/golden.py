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


def unique_consecutive_golden(
    x, *, return_idx=False, return_counts=True, axis=1000, out_idx=9, **kwargs
):
    import torch

    ori_dtype = x.dtype
    is_bfloat16 = ori_dtype.name == "bfloat16"
    if is_bfloat16:
        x = x.view(np.int16)
    elif ori_dtype == np.uint16:
        x = x.astype(np.int16)
    elif ori_dtype == np.uint32:
        x = x.astype(np.int32)
    elif ori_dtype == np.uint64:
        x = x.astype(np.int64)

    if is_bfloat16:
        input_t = torch.from_numpy(x).view(torch.bfloat16)
    else:
        input_t = torch.from_numpy(x)
    force_int64_counts = out_idx == 9
    idx_dtype = np.int64 if force_int64_counts else np.int32

    if x.size == 0:
        y0 = np.array([], dtype=ori_dtype)
        y1 = np.array([], dtype=idx_dtype)
        y2 = np.array([], dtype=idx_dtype)
    else:
        value, idx, count = torch.unique_consecutive(
            input_t, return_inverse=True, return_counts=True
        )

        y0 = (
            value.view(torch.int16).numpy().view(np.dtype("bfloat16"))
            if is_bfloat16
            else value.numpy()
        )
        if not is_bfloat16:
            if ori_dtype == np.uint16:
                y0 = y0.astype(np.uint16)
            elif ori_dtype == np.uint32:
                y0 = y0.astype(np.uint32)
            elif ori_dtype == np.uint64:
                y0 = y0.astype(np.uint64)

        y1 = np.ones([1], dtype=idx_dtype)
        if return_counts:
            y2 = count.numpy().astype(idx_dtype)
        else:
            y2 = np.ones([1], dtype=idx_dtype)

    return y0, y1, y2
