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

"""CPU regressions for binary32 ROI coverage, independent of gradient accuracy.

Run this file directly with Python and installed NumPy/PyTorch. To additionally
compare against the independent design reference, put operator-artifacts next
to ops-nn or set PSROI_ARTIFACT_GOLDEN to its thirdparty_golden/golden.py file.
"""

import os
from pathlib import Path
import runpy
import unittest

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch


GOLDEN = runpy.run_path(str(Path(__file__).with_name("golden.py")))
ARTIFACT_DEFAULT = (
    Path(__file__).resolve().parents[5]
    / "operator-artifacts/cannbot-simt/PSROIPoolingGradV2D"
    / "deliverables/thirdparty_golden/golden.py"
)


def coordinate_cases():
    """Each expected tensor is specified directly, without deriving bin edges."""
    x = np.zeros((1, 1, 31, 31), dtype=np.float32)
    x[0, 0, 30, 30] = 1.0
    rois = np.array([0, 1, 1, 1, 1], dtype=np.float32).reshape(1, 5, 1)
    expected = np.zeros((1, 961, 2, 2), dtype=np.float32)
    expected[0, 960, 1, 1] = 1.0
    yield "se_binary32_boundary", x, rois, float(np.float32(31 / 61)), 31, expected

    x = np.array([1, 2], dtype=np.float32).reshape(2, 1, 1, 1)
    rois = np.array(
        [[0, 0], [0.5, 2.5], [0.5, 2.5], [0.5, 2.5], [0.5, 2.5]], dtype=np.float32
    )[None]
    expected = np.zeros((1, 1, 4, 4), dtype=np.float32)
    expected[0, 0, 0, 0] = 1.0
    expected[0, 0, 2, 2] = 2.0
    yield "nearest_even_half_integers", x, rois, 1.0, 1, expected

    x = np.ones((1, 1, 1, 1), dtype=np.float32)
    rois = np.zeros((1, 5, 1), dtype=np.float32)
    expected = np.zeros((1, 1, 3, 3), dtype=np.float32)
    expected[0, 0, 0, 0] = 1.0
    yield "scale_rounded_before_multiply", x, rois, 1.0 + 2**-25, 1, expected

    # A higher-precision transport value must be converted to binary32 before
    # rounding to an integer: this becomes 0.5, whose nearest-even integer is 0.
    x = np.ones((1, 1, 1, 1), dtype=np.float64)
    rois = np.full((1, 5, 1), np.nextafter(0.5, 1.0), dtype=np.float64)
    rois[:, 0, :] = 0.0
    yield "cast_before_nearest_even", x, rois, 1.0, 1, expected


class GoldenCoordinateTests(unittest.TestCase):
    def test_cpu_and_third_party_match_explicit_coverage(self):
        cpu = GOLDEN["golden_ps_roi_pooling_grad_v2"]
        third_party_type = GOLDEN["PSROIPoolingGradV2DTestSpec"].TorchDeviceReferenceImpl
        for name, x, rois, scale, group, expected in coordinate_cases():
            attrs = dict(
                spatial_scale=scale, output_dim=1, group_size=group, input_size=expected.shape[-2:]
            )
            for dtype in (np.float32, np.float64):
                # Preserve the float64 transport boundary for the final case.
                args = (x.astype(dtype), rois.astype(dtype))
                with self.subTest(case=name, dtype=dtype, reference="cpu"):
                    mode = "Promote" if dtype == np.float64 else "Enable"
                    result = cpu(*args, **attrs, golden_mode=mode)[0]
                    np.testing.assert_array_equal(result, expected)
                    self.assertEqual(result.dtype, dtype)
                with self.subTest(case=name, dtype=dtype, reference="third_party"):
                    result = third_party_type(**attrs)(*(torch.from_numpy(a) for a in args))[0]
                    np.testing.assert_array_equal(result.numpy(), expected)

    def test_independent_artifact_reference(self):
        reference_path = Path(os.environ.get("PSROI_ARTIFACT_GOLDEN", ARTIFACT_DEFAULT))
        if not reference_path.is_file():
            if "PSROI_ARTIFACT_GOLDEN" in os.environ:
                self.fail(f"PSROI_ARTIFACT_GOLDEN does not exist: {reference_path}")
            self.skipTest("Set PSROI_ARTIFACT_GOLDEN or provide a sibling operator-artifacts checkout")
        artifact = runpy.run_path(str(reference_path))
        for name, x, rois, scale, group, expected in coordinate_cases():
            attrs = dict(
                spatial_scale=scale, output_dim=1, group_size=group, input_size=expected.shape[-2:]
            )
            with self.subTest(case=name, reference="independent_binary32"):
                result = artifact["golden_psroi_pooling_grad_v2_d"](
                    x.astype(np.float32), rois.astype(np.float32), **attrs
                )
                np.testing.assert_array_equal(result, expected)
            for dtype in (np.float32, np.float64):
                with self.subTest(case=name, dtype=dtype, reference="artifact_third_party"):
                    args = (torch.from_numpy(x.astype(dtype)), torch.from_numpy(rois.astype(dtype)))
                    result = artifact["ThirdPartyImpl"](**attrs)(*args)[0]
                    np.testing.assert_array_equal(result.numpy(), expected)


if __name__ == "__main__":
    unittest.main()
