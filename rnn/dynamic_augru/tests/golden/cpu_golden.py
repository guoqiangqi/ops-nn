#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""TTK NumPy I/O bridge to the shared Torch CPU reference."""

import importlib.util
from functools import wraps
from pathlib import Path

import numpy as np
import torch

__spec__ = {"dynamic_augru": "DynamicAUGRUTestSpec"}


def _load_asset(name):
    path = Path(__file__).resolve().parents[1] / "assets" / (name + ".py")
    spec = importlib.util.spec_from_file_location("dynamic_augru_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_reference = _load_asset("golden")


def dynamic_augru_golden(*args, **kwargs):
    # Preserve the previous NumPy dtype argument at the I/O boundary.
    dtype = kwargs.get("state_dtype")
    if dtype is not None and not isinstance(dtype, torch.dtype):
        kwargs["state_dtype"] = torch.from_numpy(np.empty((), dtype=dtype)).dtype
    return {name: value.detach().cpu().numpy() for name, value in _reference.dynamic_augru_golden(*args, **kwargs).items()}


class DynamicAUGRUTestSpec:
    customize_inputs = staticmethod(_load_asset("inputs").dynamic_augru_inputs)

    @staticmethod
    @wraps(_reference.DynamicAUGRUTestSpec.golden)
    def golden(*args, **kwargs):
        return [value.detach().cpu().numpy() for value in _reference.DynamicAUGRUTestSpec.golden(*args, **kwargs)]

    compare = staticmethod(_reference.DynamicAUGRUTestSpec.compare)
    tolerance = _reference.DynamicAUGRUTestSpec.tolerance
