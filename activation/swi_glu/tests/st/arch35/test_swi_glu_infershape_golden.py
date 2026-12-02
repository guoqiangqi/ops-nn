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

import runpy
import unittest
from pathlib import Path

import numpy as np
import torch
from es_nn import SwiGlu
from ge.es import GraphBuilder
from ge.ge_global import GeApi
from ge.utils import GeUtils


class TestSwiGluInferShapeGolden(unittest.TestCase):
    def test_odd_axis_with_even_suffix(self):
        x = np.linspace(-1, 1, 24, dtype=np.float32).reshape(2, 3, 4)
        GeApi.ge_initialize({"ge.graphRunMode": "0"})
        try:
            builder = GraphBuilder("swi_glu_odd_axis")
            x_node = builder.create_input(0, shape=list(x.shape))
            graph = builder.build_and_reset([SwiGlu(x_node, dim=1)])
            GeUtils.infer_shape(graph, [list(x.shape)])
            node = next(
                node for node in graph.get_direct_nodes() if node.type == "SwiGlu"
            )
            output_shape = tuple(node.get_output_desc(0).shape)
        finally:
            GeApi.ge_finalize()

        self.assertEqual(output_shape, (2, 6))
        plugin = runpy.run_path(
            str(Path(__file__).resolve().parents[2] / "assets" / "golden.py")
        )
        spec = plugin[plugin["__spec__"]["aclnnSwiGlu"]]
        left, right = np.split(x.reshape(2, 12), 2, axis=1)
        expected = left / (1 + np.exp(-left)) * right
        out = np.empty(output_shape, dtype=x.dtype)
        for inputs, output in ((x, out), (torch.from_numpy(x), torch.from_numpy(out))):
            with self.subTest(input_type=type(inputs).__name__):
                (actual,) = spec.golden(inputs, 1, output)
                self.assertEqual(tuple(actual.shape), output_shape)
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
