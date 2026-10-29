# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU regression tests for CTC backward input generation."""

import importlib.util
from pathlib import Path

import pytest
import torch

_PATH = Path(__file__).parents[1] / "assets" / "golden.py"
_SPEC = importlib.util.spec_from_file_location("ctc_loss_v2_grad_golden", _PATH)
_G = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_G)


def _customize(api, tensors, input_lengths, target_lengths, name):
    spec = (
        _G.AclnnCtcLossBackwardTestSpec if api == "aclnn" else _G.CtcLossBackwardE2eSpec
    )
    kwargs = {"zeroInfinity": True} if api == "aclnn" else {"zero_infinity": True}
    spec.customize_inputs(
        *tensors[:3],
        input_lengths,
        target_lengths,
        *tensors[3:],
        blank=0,
        testcase_name=name,
        **kwargs,
    )


@pytest.mark.parametrize("api", ["aclnn", "e2e"])
@pytest.mark.parametrize("shape", [(1, 0), (0,)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.bool])
def test_single_class_empty_targets(api, shape, dtype):
    tensors = (
        torch.empty(1),
        torch.empty(4, 1, 1),
        torch.empty(shape, dtype=dtype),
        torch.empty(1),
        torch.empty(1, 4, 1),
    )
    _customize(api, tensors, [4], [0], "single_class_empty_target")
    grad, lp, target, nll, alpha = tensors
    assert target.shape == shape
    expected_nll, expected_alpha = torch.ops.aten._ctc_loss(
        lp, target.long(), [4], [0], 0, True
    )
    torch.testing.assert_close(nll, expected_nll)
    torch.testing.assert_close(alpha, expected_alpha)
    result = _G._ctc_loss_backward_core(grad, lp, target, [4], [0], nll, alpha, 0, True)
    torch.testing.assert_close(result, torch.zeros_like(lp))


@pytest.mark.parametrize("api", ["aclnn", "e2e"])
def test_nonempty_targets_still_require_a_nonblank_label(api):
    tensors = (
        torch.empty(1),
        torch.empty(4, 1, 1),
        torch.empty(1, 1, dtype=torch.int64),
        torch.empty(1),
        torch.empty(1, 4, 3),
    )
    with pytest.raises(ValueError, match="不存在合法"):
        _customize(api, tensors, [4], [1], "nonempty_single_class")


@pytest.mark.parametrize("api", ["aclnn", "e2e"])
def test_log_alpha_invalid_rows_and_columns_are_initialized(api, monkeypatch):
    forward = torch.ops.aten._ctc_loss
    il, tl = [4, 0, 3], [2, 0, 2]

    def poisoned_forward(*args):
        nll, alpha = forward(*args)
        for batch, length in enumerate(il):
            alpha[batch, length:, :] = 123.0
            alpha[batch, :, 2 * tl[batch] + 1 :] = 456.0
        return nll, alpha

    monkeypatch.setattr(torch.ops.aten, "_ctc_loss", poisoned_forward)
    tensors = (
        torch.empty(3),
        torch.empty(4, 3, 5),
        torch.empty(3, 2, dtype=torch.int64),
        torch.empty(3),
        torch.empty(3, 4, 5),
    )
    _customize(api, tensors, il, tl, "mixed_zero_input_lengths")
    alpha = tensors[-1]
    for batch, length in enumerate(il):
        assert torch.isneginf(alpha[batch, length:, :]).all()
        assert torch.isneginf(alpha[batch, :, 2 * tl[batch] + 1 :]).all()
    nll, expected_alpha = forward(tensors[1], tensors[2], il, tl, 0, True)
    torch.testing.assert_close(tensors[3], nll)
    for batch, length in enumerate(il):
        torch.testing.assert_close(
            alpha[batch, :length, : 2 * tl[batch] + 1],
            expected_alpha[batch, :length, : 2 * tl[batch] + 1],
        )
