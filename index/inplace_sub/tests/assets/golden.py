# Copyright (c) 2026 Huawei Technologies Co., Ltd.

import numpy as np
import torch

__golden__ = {"kernel": {"inplace_sub": "inplace_sub_golden"}}


def inplace_sub_golden(x, indices, v, **kwargs):
    if str(x.dtype) == "bfloat16":
        import ml_dtypes

        y = torch.tensor(x.astype(np.float32), dtype=torch.bfloat16)
        updates = torch.tensor(v.astype(np.float32), dtype=torch.bfloat16)
        idx = torch.from_numpy(indices.astype(np.int64))
        y.index_put_((idx,), -updates, accumulate=True)
        return y.float().numpy().astype(ml_dtypes.bfloat16)
    else:
        y = torch.from_numpy(np.array(x, copy=True))
        updates = torch.from_numpy(v)
    idx = torch.from_numpy(indices.astype(np.int64))
    y.index_put_((idx,), -updates, accumulate=True)
    return y.numpy()
