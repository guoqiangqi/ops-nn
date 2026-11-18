# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU regressions for empty reductions and unchanged nonempty golden results."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from en_dtypes import hifloat8

_SPEC = importlib.util.spec_from_file_location(
    "rms_norm_grad_quant_golden", Path(__file__).parents[1] / "assets" / "golden.py"
)
_GOLDEN = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_GOLDEN)

_EMPTY_SHAPES = [
    pytest.param((0,), (64,), id="empty_batch"),
    pytest.param((2,), (0,), id="empty_gamma"),
    pytest.param((0,), (0,), id="both_empty"),
    pytest.param((2, 0), (3, 5), id="multidimensional_empty_batch"),
]
_OUTPUT_DTYPES = [(2, np.int8), (34, hifloat8)]


def _convert_inputs(values, api):
    return tuple(
        torch.from_numpy(value) if api == "aclnn" and value is not None else value
        for value in values
    )


def _make_inputs(rstd_shape, gamma_shape, api, scale=0.0):
    shape = rstd_shape + gamma_shape
    return _convert_inputs(
        (
            np.full(shape, 3.0, dtype=np.float32),
            np.full(shape, 2.0, dtype=np.float32),
            np.full(rstd_shape, 7.0, dtype=np.float32),
            np.full(gamma_shape, 1.5, dtype=np.float32),
            np.array([scale], dtype=np.float32),
            np.array([3], dtype=np.int32),
        ),
        api,
    )


def _golden(inputs, api, dst_type, dtype, div_mode=True):
    if api == "kernel":
        results = _GOLDEN.RmsNormGradQuantTestSpec.golden(
            *inputs, dst_type=dst_type, div_mode=div_mode
        )
    else:
        results = _GOLDEN.AclnnRmsNormGradQuantTestSpec.golden(
            *inputs,
            dx_out=np.empty(inputs[1].shape, dtype=dtype),
            div_mode=div_mode,
        )
    for result in results:
        assert isinstance(result, torch.Tensor) == (api == "aclnn" and dst_type == 2)
    dx, dgamma = map(np.asarray, results)
    assert dx.dtype == np.dtype(dtype)
    assert dgamma.dtype == np.float64
    return dx, dgamma


def _customize(inputs, api):
    spec = (
        _GOLDEN.RmsNormGradQuantTestSpec
        if api == "kernel"
        else _GOLDEN.AclnnRmsNormGradQuantTestSpec
    )
    results = spec.customize_inputs(*inputs)
    assert len(results) == len(inputs)
    for result, original in zip(results, inputs):
        assert result is original
    return results


@pytest.mark.parametrize("api", ["kernel", "aclnn"])
@pytest.mark.parametrize("dst_type,dtype", _OUTPUT_DTYPES)
@pytest.mark.parametrize("rstd_shape,gamma_shape", _EMPTY_SHAPES)
def test_empty_reduction_is_zero(rstd_shape, gamma_shape, dst_type, dtype, api):
    inputs = _make_inputs(rstd_shape, gamma_shape, api)
    with np.errstate(all="raise"):
        dx, dgamma = _golden(inputs, api, dst_type, dtype)
    assert dx.shape == inputs[1].shape
    assert dx.size == 0
    assert dgamma.shape == gamma_shape
    np.testing.assert_array_equal(dgamma, np.zeros(gamma_shape, dtype=np.float64))
    assert inputs[4].item() == 0.0


@pytest.mark.parametrize("api", ["kernel", "aclnn"])
@pytest.mark.parametrize("rstd_shape,gamma_shape", _EMPTY_SHAPES)
def test_empty_customization_preserves_inputs(rstd_shape, gamma_shape, api):
    inputs = _make_inputs(rstd_shape, gamma_shape, api)
    before = [np.asarray(value).copy() for value in inputs]
    with np.errstate(all="raise"):
        results = _customize(inputs, api)
    for result, expected in zip(results, before):
        np.testing.assert_array_equal(np.asarray(result), expected)


@pytest.mark.parametrize("api", ["kernel", "aclnn"])
@pytest.mark.parametrize("dst_type,dtype", _OUTPUT_DTYPES)
@pytest.mark.parametrize("div_mode,scale,offset", [(True, 0.25, None), (False, 4.0, 3)])
def test_nonempty_values_are_unchanged(div_mode, scale, offset, dst_type, dtype, api):
    inputs = _convert_inputs(
        (
            np.array([[1, -1], [2, 1]], dtype=np.float32),
            np.array([[1, 2], [3, 4]], dtype=np.float32),
            np.array([0.5, 0.25], dtype=np.float32),
            np.array([2, -1], dtype=np.float32),
            np.array([scale], dtype=np.float32),
            None if offset is None else np.array([offset], dtype=np.int32),
        ),
        api,
    )
    dx, dgamma = _golden(inputs, api, dst_type, dtype, div_mode)
    # Hand-computed dx before quantization is [[3/4, 0], [13/16, -1/2]].
    expected = np.array([[3, 0], [3 if dst_type == 2 else 3.25, -2]])
    expected = (expected + (offset or 0)).astype(dtype)
    np.testing.assert_array_equal(dx, expected)
    np.testing.assert_array_equal(dgamma, [2.0, 0.0])


@pytest.mark.parametrize("api", ["kernel", "aclnn"])
@pytest.mark.parametrize("scale,expected_scale", [(0.0, 1.0), (2.5, 2.5)])
def test_nonempty_customization_is_unchanged(scale, expected_scale, api):
    inputs = _make_inputs((2,), (2,), api, scale)
    before = [np.asarray(value).copy() for value in inputs]
    results = _customize(inputs, api)
    # x is uniformly 2, so saved rstd is 1 / sqrt(4 + 1e-5).
    np.testing.assert_allclose(np.asarray(results[2]), 0.4999993750011718, rtol=1e-7)
    assert np.asarray(results[2]).dtype == before[2].dtype
    assert results[4].item() == expected_scale
    for index in (0, 1, 3, 5):
        np.testing.assert_array_equal(np.asarray(results[index]), before[index])


@pytest.mark.parametrize("api", ["kernel", "aclnn"])
def test_nonempty_division_still_rejects_zero_scale(api):
    inputs = _make_inputs((2,), (2,), api)
    with pytest.raises(ValueError, match="scales_x must be nonzero"):
        _golden(inputs, api, 2, np.int8)
