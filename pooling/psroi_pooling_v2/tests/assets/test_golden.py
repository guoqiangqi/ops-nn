# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import importlib.util
from pathlib import Path

import numpy as np
import torch


def _load_golden():
    path = Path(__file__).with_name("golden.py")
    spec = importlib.util.spec_from_file_location("psroi_pooling_v2_golden_test_asset", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GOLDEN = _load_golden()


def _mixed_rois(dtype):
    rois = np.zeros((2, 5, 4), dtype=dtype)
    rois[0, 1, 1] = -1
    rois[0, 1, 2] = np.nan
    rois[0, 1, 3] = np.inf
    rois[1, 0, :] = np.array([1, 2, -1, 0], dtype=dtype)
    return rois


def test_invalid_rois_zero_only_their_outputs():
    x = np.array([3, 7], dtype=np.float32).reshape(2, 1, 1, 1)
    output = GOLDEN.psroi_pooling_v2_golden(
        x,
        _mixed_rois(np.float32),
        spatial_scale=1.0,
        output_dim=1,
        group_size=1,
    )[0]

    expected = np.array([3, 0, 0, 0, 7, 0, 0, 3], dtype=np.float32)
    np.testing.assert_array_equal(output.reshape(-1), expected)


def test_zero_fallback_supports_promote_mode():
    x = np.array([5], dtype=np.float64).reshape(1, 1, 1, 1)
    rois = np.zeros((1, 5, 2), dtype=np.float64)
    rois[0, 0, 1] = 1
    output = GOLDEN.psroi_pooling_v2_golden(
        x,
        rois,
        spatial_scale=1.0,
        output_dim=1,
        group_size=1,
        golden_mode="Promote",
    )[0]

    assert output.dtype == np.float64
    np.testing.assert_array_equal(output.reshape(-1), np.array([5, 0], dtype=np.float64))


def test_device_reference_uses_the_same_zero_fallback():
    x = torch.tensor([3, 7], dtype=torch.float32).reshape(2, 1, 1, 1)
    rois = torch.from_numpy(_mixed_rois(np.float32))
    reference = GOLDEN.PsroiPoolingV2TestSpec.TorchDeviceReferenceImpl(
        spatial_scale=1.0,
        output_dim=1,
        group_size=1,
    )
    output = reference(x, rois)[0]

    expected = torch.tensor([3, 0, 0, 0, 7, 0, 0, 3], dtype=torch.float32)
    torch.testing.assert_close(output.reshape(-1), expected)


def test_device_reference_does_not_call_cpu_golden_core():
    original = GOLDEN._psroi_pooling_v2_torch_core
    GOLDEN._psroi_pooling_v2_torch_core = lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("GPU reference called CPU Golden Core")
    )
    try:
        reference = GOLDEN.PsroiPoolingV2TestSpec.TorchDeviceReferenceImpl(
            spatial_scale=1.0,
            output_dim=1,
            group_size=1,
        )
        output = reference(
            torch.ones((1, 1, 1, 2), dtype=torch.float32),
            torch.tensor([[[0], [0], [0], [1], [0]]], dtype=torch.float32),
        )[0]
    finally:
        GOLDEN._psroi_pooling_v2_torch_core = original

    torch.testing.assert_close(output, torch.ones((1, 1, 1, 1), dtype=torch.float32))


def test_device_reference_matches_npu_float32_extreme_reduction():
    reference = GOLDEN.PsroiPoolingV2TestSpec.TorchDeviceReferenceImpl(
        spatial_scale=1.0,
        output_dim=1,
        group_size=1,
    )
    output = reference(
        torch.full((1, 1, 1, 10), torch.finfo(torch.float32).max),
        torch.tensor([[[0], [0], [0], [9], [0]]], dtype=torch.float32),
    )[0]

    assert torch.isnan(output).all()
