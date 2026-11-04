# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Regression checks for empty reductions in the five-output references."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


_SPEC = importlib.util.spec_from_file_location(
    "add_rms_norm_dynamic_quant_golden",
    Path(__file__).resolve().parents[1] / "assets/golden.py",
)
_GOLDEN = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_GOLDEN)


def _five_outputs(interface, reference, x1, x2, gamma, smooth1, smooth2, mask=None):
    specs = {
        "native_v1": _GOLDEN.NativeV1TestSpec,
        "aclnn_v1": _GOLDEN.AclnnV1TestSpec,
        "aclnn_v2": _GOLDEN.AclnnV2TestSpec,
    }
    spec = specs[interface]
    function = spec.golden if reference == "numpy" else spec.third_party["torch"]
    args = (x1, x2, gamma, smooth1, smooth2)
    if interface == "native_v1":
        return function(*args, epsilon=0.0, output_mask=mask)
    if reference == "torch":
        function = function()
    input_count = 5 if interface == "aclnn_v1" else 6
    dtypes = ("float16",) * input_count + (
        "int8",
        "int8",
        "float16",
        "float32",
        "float32",
    )
    if interface == "aclnn_v1":
        return function(*args, 0.0, tensor_dtypes=dtypes)
    return function(*args, None, 0.0, mask, tensor_dtypes=dtypes)


@pytest.mark.parametrize("interface", ["native_v1", "aclnn_v1", "aclnn_v2"])
@pytest.mark.parametrize("reference", ["numpy", "torch"])
@pytest.mark.parametrize("shape", [(2, 0), (0, 64), (0, 0)])
def test_empty_input_checks_every_enabled_scale(interface, reference, shape):
    x = np.empty(shape, dtype=np.float16)
    gamma = np.ones(shape[-1], dtype=np.float16)
    outputs = _five_outputs(interface, reference, x, x, gamma, gamma, gamma)
    assert len(outputs) == 5
    for output in outputs[:3]:
        assert output.shape == shape
        assert output.size == 0
    for scale in outputs[3:]:
        assert isinstance(scale, np.ndarray)
        assert scale.shape == shape[:-1]
        assert scale.dtype == np.float32
        assert np.isneginf(scale).all()


@pytest.mark.parametrize("reference", ["numpy", "torch"])
def test_only_second_output_keeps_first_scale_disabled(reference):
    x = np.empty((2, 0), dtype=np.float16)
    gamma = np.empty((0,), dtype=np.float16)
    outputs = _five_outputs(
        "aclnn_v2", reference, x, x, gamma, None, None, mask=(False, True)
    )
    assert outputs[0] is None
    assert outputs[3] is None
    assert outputs[1].shape == (2, 0)
    np.testing.assert_array_equal(
        outputs[4], np.array([-np.inf, -np.inf], dtype=np.float32)
    )


@pytest.mark.parametrize("interface", ["native_v1", "aclnn_v1", "aclnn_v2"])
@pytest.mark.parametrize("reference", ["numpy", "torch"])
def test_finite_symmetric_row_retains_quantization(interface, reference):
    x = np.array([[0.5, -0.5]], dtype=np.float16)
    gamma = np.ones(2, dtype=np.float16)
    outputs = _five_outputs(interface, reference, x, x, gamma, gamma, 2 * gamma)
    # The residual has unit RMS, so both quantized rows are exactly [127, -127].
    for quantized in outputs[:2]:
        np.testing.assert_array_equal(quantized, np.array([[127, -127]], dtype=np.int8))
    np.testing.assert_array_equal(outputs[2], np.array([[1.0, -1.0]], dtype=np.float16))
    np.testing.assert_allclose(outputs[3], [1.0 / 127], rtol=1e-7, atol=0)
    np.testing.assert_allclose(outputs[4], [2.0 / 127], rtol=1e-7, atol=0)


@pytest.mark.parametrize("interface", ["native_v2", "torch_api"])
@pytest.mark.parametrize("reference", ["numpy", "torch"])
def test_other_interfaces_retain_empty_scale_behavior(interface, reference):
    spec = (
        _GOLDEN.NativeV2TestSpec if interface == "native_v2" else _GOLDEN.TorchTestSpec
    )
    function = spec.golden if reference == "numpy" else spec.third_party["torch"]
    x = np.empty((2, 0), dtype=np.float16)
    gamma = np.empty((0,), dtype=np.float16)
    outputs = function(x, x, gamma, smooth_scale1=gamma, smooth_scale2=gamma)
    assert len(outputs) == (7 if interface == "native_v2" else 5)
    assert outputs[-2] is None
    assert outputs[-1] is None
