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

Tolerance: ``binary_equal`` (maps to ``BinaryComparison`` — raw byte-level
SHA256 comparison). This is consistent with SE §5.5 ``binary, rtol=0,
atol=0``: in TTK, ``binary``/``bin``/``binary_equal`` are all registered to
the same ``BinaryComparison`` class. The operator is a bit-exact
non-computational搬运 (vector_dup(0) + data_move), so ``binary_equal`` is
the contractually correct standard per golden.md §0.7 decision table
("浮点搬运、view/copy 或其他 bit-exact 契约 → binary_equal").

No ``pre_compare`` hook is needed: the kernel has been fixed by op_dev to
emit canonical ``+0.0`` (0x00000000), matching ``torch.zeros`` output.

SE reference: outputs/npu_alloc_float_status/01_npu_alloc_float_status_se.md
  - Section 5.2: output = zeros(8, dtype=float32)
  - Section 5.5: binary comparison (rtol=0, atol=0)
  - Section 6.6: aclnn interface defined (aclnnNPUAllocFloatStatus)
"""

import torch

__spec__ = {
    "npu_alloc_float_status": "NpuAllocFloatStatusTestSpec",
    "aclnnNPUAllocFloatStatus": "AclnnNPUAllocFloatStatusTestSpec",
}


def _torch_compute():
    """Shared computation core: produce 8 float32 zeros on caller device.

    This is a bit-exact non-computational operator (vector_dup(0) + data_move).
    The output is always identical regardless of any input or Promote mode.
    """
    return torch.zeros(8, dtype=torch.float32)


class NpuAllocFloatStatusTestSpec:
    """Kernel/GEIR TestSpec for npu_alloc_float_status.

    The operator has no tensor inputs. Output is fixed: shape=(8,),
    dtype=float32, all zeros.

    Golden: ``torch.zeros(8, dtype=torch.float32)``.

    Tolerance: ``binary_equal`` — the TTK-legal ``Spec.tolerance`` standard
    that maps to ``BinaryComparison`` (raw byte-level SHA256 comparison).
    This is consistent with SE §5.5 ``binary, rtol=0, atol=0``: in TTK,
    ``binary``/``bin``/``binary_equal`` all map to the same
    ``BinaryComparison`` class. The operator is a bit-exact non-computational
    搬运 (vector_dup(0) + data_move), so ``binary_equal`` is the
    contractually correct standard per golden.md §0.7 decision table
    ("浮点搬运、view/copy 或其他 bit-exact 契约 → binary_equal").

    No ``pre_compare`` hook is used: op_dev has fixed the kernel to emit
    canonical ``+0.0`` (0x00000000), matching ``torch.zeros`` output, so
    byte-level comparison passes directly without any normalization.

    GEIR third-party: a ``torch`` provider is declared so the asset remains
    GEIR-dispatchable; GEIR三方实跑时可用 ``--compare cross_check`` 临时覆盖
    binary_equal 默认门禁 (``cli_cross_check_override`` activation).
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


class AclnnNPUAllocFloatStatusTestSpec:
    """ACLNN TestSpec for aclnnNPUAllocFloatStatus.

    The aclnn interface (SE section 6.6) has no input tensors and one output
    tensor ``data`` (shape=(8,), dtype=float32). Golden receives torch.Tensor
    inputs per ACLNN convention, but this operator needs none.

    Golden: ``torch.zeros(8, dtype=torch.float32)``.

    Tolerance: ``binary_equal`` — the TTK-legal ``Spec.tolerance`` standard
    that maps to ``BinaryComparison`` (raw byte-level SHA256 comparison).
    This is consistent with SE §5.5 ``binary, rtol=0, atol=0``: in TTK,
    ``binary``/``bin``/``binary_equal`` all map to the same
    ``BinaryComparison`` class. The operator is a bit-exact non-computational
    搬运 (vector_dup(0) + data_move), so ``binary_equal`` is the
    contractually correct standard per golden.md §0.7 decision table
    ("浮点搬运、view/copy 或其他 bit-exact 契约 → binary_equal").

    No ``pre_compare`` hook is used: op_dev has fixed the kernel to emit
    canonical ``+0.0`` (0x00000000), matching ``torch.zeros`` output, so
    byte-level comparison passes directly without any normalization.
    """

    def golden(**kwargs):
        """Return [torch.zeros(8, float32)] as the expected output."""
        result = _torch_compute()
        return [result]

    tolerance = {
        "float32": {"standard": "binary_equal"},
    }
