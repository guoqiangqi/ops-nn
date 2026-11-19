# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import tempfile
import unittest
from pathlib import Path

from gen_ops_soc import grouped


class TestOperatorGrouping(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def add_operator(self, name):
        host = self.root / "matmul" / name / "op_host"
        host.mkdir(parents=True)
        (host / f"{name}_def.cpp").write_text(
            'this->AICore().AddConfig("ascend910b");', encoding="utf-8"
        )

    def test_empty_input_has_requested_group_count(self):
        self.assertEqual(grouped(str(self.root), "ascend910b", 3), [[], [], []])

    def test_full_preallocated_slots_do_not_divide_by_zero(self):
        self.add_operator("mat_mul_v3")
        self.assertEqual(grouped(str(self.root), "ascend910b", 1), [["mat_mul_v3"]])

    def test_operators_are_not_lost_when_slots_are_fewer_than_presets(self):
        for name in ("mat_mul_v3", "gemm_v3", "custom_test"):
            self.add_operator(name)
        groups = grouped(str(self.root), "ascend910b", 1)
        self.assertEqual(len(groups), 1)
        self.assertCountEqual(groups[0], ("mat_mul_v3", "gemm_v3", "custom_test"))

    def test_additional_operators_use_available_slots(self):
        for name in ("mat_mul_v3", "gemm_v3", "custom_test"):
            self.add_operator(name)
        groups = grouped(str(self.root), "ascend910b", 5)
        self.assertEqual(len(groups), 5)
        self.assertCountEqual(
            [name for group in groups for name in group],
            ("mat_mul_v3", "gemm_v3", "custom_test"),
        )

    def test_invalid_group_count_raises_value_error(self):
        with self.assertRaises(ValueError):
            grouped(str(self.root), "ascend910b", 0)


if __name__ == "__main__":
    unittest.main()
