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
import torch

__golden__ = {"kernel": {"inplace_sub": "inplace_sub_golden"}}


def _prepare_updates(updates, idx, y_rank):
    if updates.ndim == idx.ndim and y_rank > 1:
        return updates.reshape(updates.shape + (1,) * (y_rank - 1))
    return updates


def inplace_sub_golden(x, indices, v, **kwargs):
    if str(x.dtype) == "bfloat16":
        import ml_dtypes

        y = torch.tensor(x.astype(np.float32), dtype=torch.bfloat16)
        updates = torch.tensor(v.astype(np.float32), dtype=torch.bfloat16)
        idx = torch.from_numpy(indices.astype(np.int64))
        updates = _prepare_updates(updates, idx, y.dim())
        y.index_put_((idx,), -updates, accumulate=True)
        return y.float().numpy().astype(ml_dtypes.bfloat16)
    else:
        y = torch.from_numpy(np.array(x, copy=True))
        updates = torch.from_numpy(v)
    idx = torch.from_numpy(indices.astype(np.int64))
    updates = _prepare_updates(updates, idx, y.dim())
    y.index_put_((idx,), -updates, accumulate=True)
    return y.numpy()
