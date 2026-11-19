#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Regression tests for tiled CosineEmbeddingLoss references."""

import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


spec = importlib.util.spec_from_file_location(
    "cosine_loss_golden", Path(__file__).resolve().parents[1] / "assets" / "golden.py"
)
golden = importlib.util.module_from_spec(spec)
spec.loader.exec_module(golden)


def eager_loss(x1, x2, target, margin):
    x1, x2 = torch.broadcast_tensors(x1.double(), x2.double())
    norm1 = (x1.square().sum(1) + 1e-12).sqrt()
    norm2 = (x2.square().sum(1) + 1e-12).sqrt()
    cosine = (x1 * x2).sum(1) / (norm1 * norm2)
    return torch.where(
        target == 1,
        1 - cosine,
        torch.where(target == -1, (cosine - margin).relu(), 0.0),
    )


class TestCosineEmbeddingLossGolden(unittest.TestCase):
    def check_reductions(self, x1, x2, target, budget):
        margin = -0.25
        loss = eager_loss(x1, x2, target, margin)
        with patch.object(golden, "_CHUNK_THRESHOLD", budget):
            expected_values = {
                "none": loss,
                "sum": loss.sum().reshape(1),
                "mean": loss.mean().reshape(1),
            }
            for reduction, expected in expected_values.items():
                with self.subTest(reduction=reduction):
                    result = golden.cosine_embedding_loss_golden(
                        x1,
                        x2,
                        target,
                        margin=margin,
                        reduction=reduction,
                        output_dtypes=["float64"],
                    )
                    torch.testing.assert_close(
                        torch.from_numpy(result), expected, equal_nan=True
                    )
                    reference = golden.CosineEmbeddingLossKernelSpec.third_party[
                        "torch"
                    ]
                    compose = reference(margin=margin, reduction=reduction)
                    torch.testing.assert_close(
                        compose(x1, x2, target)[0], expected.float(), equal_nan=True
                    )

    def test_target_adds_broadcast_axes(self):
        x1 = torch.arange(15, dtype=torch.float32).reshape(1, 3, 5) - 6
        x2 = torch.arange(6, dtype=torch.float32).reshape(2, 3, 1) - 2
        target = torch.tensor([1, -1, 0]).reshape(3, 1, 1, 1)
        self.check_reductions(x1, x2, target, budget=7)

    def test_feature_axis_has_partial_final_tile(self):
        x1 = torch.arange(22, dtype=torch.float32).reshape(2, 11) - 8
        x2 = torch.arange(11, dtype=torch.float32).reshape(1, 11) - 3
        target = torch.tensor([1, -1])
        self.check_reductions(x1, x2, target, budget=4)

    def test_nan_in_first_tile_obeys_target(self):
        x1 = torch.tensor([[float("nan"), 1.0], [1.0, 1.0]])
        x2 = torch.tensor([[1.0, 1.0]])
        for label in (1, -1, 0):
            with self.subTest(first_target=label):
                self.check_reductions(x1, x2, torch.tensor([label, -1]), budget=2)


if __name__ == "__main__":
    unittest.main()
