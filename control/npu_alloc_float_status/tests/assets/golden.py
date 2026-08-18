#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2020-2026. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Golden TestSpec for npu_alloc_float_status operator.

This operator has no inputs and produces a fixed output of 8 float32 zeros.
It is a non-computational operator used for NPU float status allocation in
loss scaling / overflow detection scenarios.

Golden computation: ``torch.zeros(8, dtype=torch.float32)``.

Tolerance: ``binary_equal`` (raw byte-level SHA256 comparison). The operator
is a bit-exact non-computational operator, so ``binary_equal`` is the
contractually correct standard.
"""

import torch

__spec__ = {
    "npu_alloc_float_status": "NpuAllocFloatStatusTestSpec",
}


def _torch_compute():
    """Produce 8 float32 zeros."""
    return torch.zeros(8, dtype=torch.float32)


class NpuAllocFloatStatusTestSpec:
    """Kernel/GEIR TestSpec for npu_alloc_float_status.

    The operator has no tensor inputs. Output is fixed: shape=(8,),
    dtype=float32, all zeros.

    Golden: ``torch.zeros(8, dtype=torch.float32)``.
    Tolerance: ``binary_equal``.
    """

    def golden(**kwargs):
        """Return [zeros(8, float32)] as numpy array.

        Accepts **kwargs for TTK metadata (dtype, shape, format, etc.)
        but ignores all of them since the output is fixed.
        """
        result = _torch_compute()
        return [result.detach().cpu().numpy()]

    class ThirdPartyImpl:
        """Torch third-party provider for GEIR cross_check dispatch.

        A provider is required so GEIR can dispatch the computation to a
        remote XPU endpoint. The CLI override ``--compare cross_check``
        activates the three-way comparison during GEIR smoke testing.
        """

        def __init__(self, **kwargs):
            pass

        def __call__(self, **kwargs):
            result = _torch_compute()
            return [result]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float32": {"standard": "binary_equal"},
    }
