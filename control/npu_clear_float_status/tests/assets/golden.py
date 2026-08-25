#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You can not use this file except in compliance with the License.
# THIS PROGRAM IS PROVIDED ON AN "AS IS" BASIS, WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""
Golden TestSpec for npu_clear_float_status operator.

NPUClearFloatStatus is an Ascend NPU hardware status management operator.
It clears the float overflow status register on each AI core.
Output is always 8 float32 zeros, independent of input data.

SE reference:
  - Section 5.2: data = zeros(8, dtype=float32)
  - Section 5.5: float32, binary comparison (rtol=0, atol=0)
  - Section 6.2: REG_OP(NPUClearFloatStatus) .INPUT(addr) .OUTPUT(data)

Note: Initial version generated from SE document pre-DEV.
      Signature must be re-verified against actual _def.cpp after DEV completion.
"""

import numpy as np
import torch

__spec__ = {
    "npu_clear_float_status": "NpuClearFloatStatusTestSpec",
}


def _torch_compute(addr):
    """
    Shared compute core for npu_clear_float_status.

    The operator's output is always 8 float32 zeros, regardless of input.
    Input addr is a placeholder tensor whose data does not participate in computation.
    The hardware side-effect (clearing overflow status register) is not simulated in Golden.

    SE reference: Section 5.2 - data = zeros(8, dtype=float32)

    Args:
        addr: torch.Tensor (float32, shape (8,)) - address placeholder

    Returns:
        torch.Tensor (float32, shape (8,)) - 8 zero values
    """
    return torch.zeros(8, dtype=torch.float32)


class NpuClearFloatStatusTestSpec:
    """
    TestSpec shared by Kernel and GEIR for npu_clear_float_status.

    Input:
        addr: numpy.ndarray (Kernel) / torch.Tensor (third_party)
              float32, shape (8,) - address placeholder, data not used

    Output:
        data: float32, shape (8,) - always 8 zeros

    Precision:
        binary_equal - output is bit-exact zeros (non-computational operator)
        GEIR CLI override: --compare cross_check activates GEIR third-party
    """

    @staticmethod
    def golden(addr, **kwargs):
        """
        Kernel/GEIR Golden function.

        Parameters:
            addr: numpy.ndarray, float32, shape (8,)
                  Address placeholder tensor. Data content does not affect output.

        Returns:
            list: [numpy.ndarray of 8 float32 zeros]

        Note:
            Declared as @staticmethod because the TTK framework resolves this
            attribute via ``getattr(cls, "golden")`` and invokes it directly as
            ``golden_func(*input_arrays, **kwargs)`` without passing an instance
            (see ttk/core_modules/plugin_loader/spec_loader.py and
            ttk/core_modules/npu/op/output_generation.py::__call_custom_golden_func).
            All TTK shipped examples follow the same "no-self" convention
            (e.g. ttk/test_spec/examples/01_minimal_golden.py).
        """
        result = _torch_compute(torch.from_numpy(np.ascontiguousarray(addr)))
        return [result.detach().cpu().numpy()]

    class ThirdPartyImpl:
        """
        Provider third-party implementation for GEIR cross-check.

        Receives original dtype torch.Tensor, independently computes output.
        Does NOT call Golden wrapper. Shares the same compute core but executes
        as an independent provider chain.

        Since output is always zeros, the provider result is deterministic
        and bit-exact regardless of input data.
        """

        def __init__(self, **kwargs):
            pass

        def __call__(self, addr, **kwargs):
            return [_torch_compute(addr)]

    # GEIR remote dispatch needs an explicit provider mapping
    third_party = {"torch": ThirdPartyImpl}

    # Bit-exact float32 output: use binary_equal (output is always zeros)
    # GEIR CLI will use --compare cross_check to activate third-party comparison
    tolerance = {
        "float32": {"standard": "binary_equal"},
    }
