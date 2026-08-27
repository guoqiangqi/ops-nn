#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------
"""foreach_minimum_scalar_list 三方 Golden — 标量列表最小值。"""

__spec__ = {
    "foreach_minimum_scalar_list": "ForeachMinimumScalarListKernelSpec",
    "aclnnForeachMinimumScalarList": "AclnnForeachMinimumScalarListSpec",
    "torch._foreach_minimum": "TorchForeachMinimumScalarListSpec",
    "torch._foreach_minimum.ScalarList": "TorchForeachMinimumScalarListSpec",
}

import numpy as np
import torch


_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "int32": {"standard": "binary_equal"},
}

_INT32_MIN = torch.iinfo(torch.int32).min
_INT32_MAX = torch.iinfo(torch.int32).max


def _to_scalar(v):
    if isinstance(v, np.ndarray):
        return v.reshape(-1)[0].item()
    if isinstance(v, torch.Tensor):
        return v.reshape(-1)[0].item()
    return v


def _to_scalars(v):
    if isinstance(v, (np.ndarray, torch.Tensor)):
        return v.reshape(-1).tolist()
    if isinstance(v, (list, tuple)):
        return [_to_scalar(t) for t in v]
    return [_to_scalar(v)]


def _numpy_to_torch(v):
    array = np.ascontiguousarray(v)
    if array.dtype.name == "bfloat16":
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _torch_to_numpy(v, dtype):
    if dtype.name == "bfloat16":
        return v.view(torch.uint16).numpy().view(dtype)
    return v.numpy()


def _is_int32_scalar_overflow(tensor, scalar):
    return tensor.dtype == torch.int32 and (scalar < _INT32_MIN or scalar > _INT32_MAX)


def _minimum_int32_overflow(tensor, scalar):
    scalar_tensor = torch.tensor(scalar, dtype=torch.int64, device=tensor.device)
    return torch.minimum(tensor.to(torch.int64), scalar_tensor).to(torch.int32)


def _foreach_minimum_scalar_list(x, scalars):
    scalar_list = _to_scalars(scalars)

    if len(x) != len(scalar_list):
        return list(torch._foreach_minimum(x, scalar_list))

    has_int32_overflow = any(
        _is_int32_scalar_overflow(tensor, scalar)
        for tensor, scalar in zip(x, scalar_list)
    )

    if not has_int32_overflow:
        return list(torch._foreach_minimum(x, scalar_list))

    result = []
    for tensor, scalar in zip(x, scalar_list):
        if _is_int32_scalar_overflow(tensor, scalar):
            result.append(_minimum_int32_overflow(tensor, scalar))
        else:
            result.append(torch._foreach_minimum([tensor], [scalar])[0])
    return result


def _tp_foreach_minimum_scalar_list(x, scalars, **kwargs):
    return _foreach_minimum_scalar_list(x, scalars)


_THIRD_PARTY = {
    "torch": _tp_foreach_minimum_scalar_list,
}


class ForeachMinimumScalarListKernelSpec:
    """Kernel/GEIR 路径 — list[np.ndarray] -> list[np.ndarray]。"""

    def golden(x, scalars, **kwargs):
        x_list = [_numpy_to_torch(t) for t in x]
        result = _foreach_minimum_scalar_list(x_list, scalars)
        return [_torch_to_numpy(r, src.dtype) for r, src in zip(result, x)]

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class AclnnForeachMinimumScalarListSpec:
    """ACLNN 路径 — list[torch.Tensor] -> list[torch.Tensor]。"""

    def golden(x, scalars, **kwargs):
        return _foreach_minimum_scalar_list(x, scalars)

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class TorchForeachMinimumScalarListSpec:
    """E2E 路径 — list[torch.Tensor] -> list[torch.Tensor]。"""

    def golden(x, scalars, **kwargs):
        return _foreach_minimum_scalar_list(x, scalars)

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE
