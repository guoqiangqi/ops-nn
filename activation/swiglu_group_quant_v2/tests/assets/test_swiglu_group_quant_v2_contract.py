# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#!/usr/bin/env python3
import importlib.util
from pathlib import Path
import unittest


MODULE_PATH = Path(__file__).with_name("swiglu_group_quant_v2_contract.py")
SPEC = importlib.util.spec_from_file_location(
    "swiglu_group_quant_v2_contract", MODULE_PATH
)
contract = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(contract)


class SwigluGroupQuantV2ContractTest(unittest.TestCase):
    def test_last_dim_flattens_leading_axes(self):
        self.assertEqual(
            contract.canonical_geometry((2, 6, 256), -1), contract.Geometry(2, 12, 128)
        )

    def test_non_last_dim_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "dim=-1"):
            contract.canonical_geometry((2, 6, 256), 1)

    def test_group_counts_keep_empty_groups(self):
        self.assertEqual(
            contract.grouping(128, (0, 40, 0, 24)), contract.Grouping(64, 4)
        )

    def test_invalid_counts_are_rejected(self):
        for counts in ((), (0, 0), (2, -1), (65,)):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                contract.grouping(64, counts)

    def test_physical_scale_layout(self):
        shapes = contract.output_shapes(65, 33, 1, 5)
        self.assertEqual(shapes.scale1, (65, 1, 2))
        self.assertEqual(shapes.scale2, (2, 33, 2))
        self.assertEqual(shapes.origin, (0,))

    def test_mode_one_has_no_second_axis_resources(self):
        shapes = contract.output_shapes(65, 33, 1, 1)
        self.assertEqual(shapes.y2, (0,))
        self.assertEqual(shapes.scale2, (0,))

    def test_scale2_offsets_retain_holes(self):
        self.assertEqual(contract.scale2_group_offsets((63, 1, 64)), (0, 1, 3))
        self.assertEqual(contract.scale2_pair_rows(128, 3), 5)

    def test_ub_budget_matches_queue_depths(self):
        single = contract.ub_budget(1, weight=True)
        dual = contract.ub_budget(5, weight=True)
        self.assertEqual(single.total, 128_128)
        self.assertEqual(dual.total, 95_040)
        self.assertEqual(single.scale2_queue + single.reciprocal2, 0)
        self.assertLessEqual(max(single.total, dual.total), 253_952)

    def test_retired_mode_four_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "1 or 5"):
            contract.output_shapes(65, 33, 1, 4)


if __name__ == "__main__":
    unittest.main()
