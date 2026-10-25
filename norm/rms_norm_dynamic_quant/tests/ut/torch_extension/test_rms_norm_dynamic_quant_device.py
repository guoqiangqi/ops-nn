# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Device-placement regression tests for rms_norm_dynamic_quant."""

import importlib

import pytest
import torch


def _npu_available():
    try:
        importlib.import_module("torch_npu")

        return hasattr(torch, "npu") and torch.npu.is_available()
    except Exception:
        return False


requires_two_npus = pytest.mark.skipif(
    not _npu_available() or torch.npu.device_count() < 2,
    reason="requires torch_npu and at least two NPU devices",
)


def _load_op():
    import cann_ops_nn

    return cann_ops_nn.rms_norm_dynamic_quant


@pytest.fixture
def restore_current_device():
    original_device = torch.npu.current_device()
    try:
        yield
    finally:
        torch.npu.set_device(original_device)


@requires_two_npus
def test_outputs_follow_input_device(restore_current_device):
    torch.npu.set_device(0)
    rms_norm_dynamic_quant = _load_op()

    x = torch.ones((4, 64), dtype=torch.float16, device="npu:1")
    gamma = torch.ones((64,), dtype=torch.float16, device="npu:1")

    y, scale = rms_norm_dynamic_quant(x, gamma)

    assert y.device == x.device
    assert scale.device == x.device
    assert y.dtype == torch.int8
    assert scale.dtype == torch.float32


@requires_two_npus
@pytest.mark.parametrize("parameter", ["gamma", "smooth_scales", "beta"])
def test_rejects_inputs_on_a_different_device(restore_current_device, parameter):
    torch.npu.set_device(0)
    rms_norm_dynamic_quant = _load_op()

    x = torch.ones((4, 64), dtype=torch.float16, device="npu:1")
    gamma = torch.ones((64,), dtype=torch.float16, device="npu:1")
    kwargs = {}
    if parameter == "gamma":
        gamma = gamma.to("npu:0")
    else:
        kwargs[parameter] = torch.ones((64,), dtype=torch.float16, device="npu:0")

    with pytest.raises(RuntimeError, match=rf"{parameter} must be on the same device as x"):
        rms_norm_dynamic_quant(x, gamma, **kwargs)
