# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A2/A3 device ST. Source CANN, then run from the repository root:

SCATTER_OPAPI_LIBRARY=/path/to/libcust_opapi.so python -m unittest \
    index.scatter_elements_v2.tests.st.arch22.test_bool_scatter_value
"""

import csv
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

import torch

from index.scatter_elements_v2.tests.st.arch35.test_scatter_elements_v2_scalar import ScatterApi


class BoolScatterValueTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scatter = ScatterApi(os.environ.get("SCATTER_OPAPI_LIBRARY", "libopapi_nn.so"))

    def test_row_widths(self):
        for width, value in ((39999, False), (40000, True), (40001, False)):
            with self.subTest(width=width):
                source = torch.full((128, width), not value, dtype=torch.bool)
                # Different targets per row; exercise both endpoints and repeated writes.
                rows = torch.arange(128)
                index = torch.stack((rows, rows, torch.zeros_like(rows), width - 1 - rows), dim=1)
                expected = source.clone().scatter_(-1, index, value)
                actual = self.scatter(source.npu(), -1, index.npu(), value, inplace=True)
                torch.testing.assert_close(actual.cpu(), expected)

    def test_first_axis_with_wide_suffix(self):
        for shape in ((8, 45000), (8, 200, 201)):
            with self.subTest(shape=shape):
                source = torch.zeros(shape, dtype=torch.bool)
                index = torch.full((4, *shape[1:]), 7, dtype=torch.int64)
                expected = source.clone().scatter_(0, index, True)
                actual = self.scatter(source.npu(), 0, index.npu(), True, inplace=True)
                torch.testing.assert_close(actual.cpu(), expected)

    def test_out_of_place_preserves_self(self):
        original = torch.zeros((128, 67), dtype=torch.bool)
        index = torch.tensor([0, 1, 66]).repeat(128, 1)
        for update in (True, torch.ones_like(index, dtype=torch.bool)):
            with self.subTest(tensor_update=isinstance(update, torch.Tensor)):
                source = original.npu()
                expected = original.clone().scatter_(1, index, update)
                device_update = update.npu() if isinstance(update, torch.Tensor) else update
                out = self.scatter(source, 1, index.npu(), device_update)
                torch.testing.assert_close(out.cpu(), expected)
                torch.testing.assert_close(source.cpu(), original)

    def test_row_dispatch(self):
        # Numerical results alone also pass when every shape runs on AI_CPU.
        case = (
            "index.scatter_elements_v2.tests.st.arch22.test_bool_scatter_value."
            "BoolScatterValueTest.test_row_widths"
        )
        application = shlex.join([sys.executable, "-m", "unittest", case])
        expected = {
            "128,39999": ("ScatterElementsV2", "MIX_AIV"),
            "128,40000": ("ScatterElements", "AI_CPU"),
            "128,40001": ("ScatterElements", "AI_CPU"),
        }
        observed = set()
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run(["msprof", f"--output={directory}", f"--application={application}"], check=True)
            for summary in Path(directory).rglob("op_summary_*.csv"):
                with summary.open(newline="") as stream:
                    for row in csv.DictReader(stream):
                        if row["OP Type"] not in ("ScatterElements", "ScatterElementsV2"):
                            continue
                        shape = row["Input Shapes"].strip('"').split(";")[0]
                        self.assertIn(shape, expected)
                        self.assertEqual((row["OP Type"], row["Task Type"]), expected[shape])
                        observed.add(shape)
        self.assertEqual(observed, set(expected))
