#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TTK golden and Cast graph for ForeachZeroInplace exception tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


__spec__ = {
    "foreach_zero_inplace": "ForeachZeroInplaceExceptionSpec",
    "torch._foreach_mul": "ForeachZeroInplaceExceptionSpec",
}


def _members(x: Any) -> tuple[Any, ...]:
    if isinstance(x, (np.ndarray, torch.Tensor)):
        return (x,)
    if isinstance(x, (tuple, list)):
        return tuple(x)
    raise TypeError(f"expected a TensorList, got {type(x).__name__}")


def _zero_clone(x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        result = x.detach().clone(memory_format=torch.preserve_format)
        result.zero_()
        return result
    result = np.array(x, copy=True)
    result.fill(0)
    return result


def _package(results: tuple[Any, ...]) -> list[Any]:
    return [results[0]] if len(results) == 1 else [results]


def __golden__(x: Any, *args: Any, **kwargs: Any) -> list[Any]:
    del args, kwargs
    return _package(tuple(_zero_clone(member) for member in _members(x)))


def _foreach_zero_cast(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """Test-only Cast -> ForeachZeroInplace chain with an observable result."""
    casted = [tensor.to(dtype=torch.float16) for tensor in tensors]
    torch._foreach_zero_(casted)
    return [tensor.to(dtype=torch.float32) for tensor in casted]


class ForeachZeroCastGraph(torch.nn.Module):
    def forward(self, tensors: list[torch.Tensor], scalar: float = 0.0) -> list[torch.Tensor]:
        del scalar
        return _foreach_zero_cast(tensors)


class ForeachZeroInplaceExceptionSpec:
    golden = staticmethod(__golden__)
    torch_graph = ForeachZeroCastGraph
    tolerance = {
        "float16": {"standard": "binary_equal"},
        "float32": {"standard": "binary_equal"},
        "int16": {"standard": "binary_equal"},
        "int32": {"standard": "binary_equal"},
        "bfloat16": {"standard": "binary_equal"},
    }
