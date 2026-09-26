# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU-only guards for shipped test assets and kernel source bindings."""

import ast
import csv
import importlib.util
from pathlib import Path
import unittest

import numpy as np

OP = Path(__file__).resolve().parents[2]
ASSETS = OP / "tests/assets/golden.py"
MODULE_SPEC = importlib.util.spec_from_file_location("lp_norm_reduce_assets", ASSETS)
GOLDEN = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(GOLDEN)


class TestAssets(unittest.TestCase):
    def test_kernel_binding(self):
        self.assertTrue((OP / "op_kernel/lp_norm_reduce.cpp").is_file())
        self.assertFalse(list((OP / "op_kernel").glob("*_apt.cpp")))
        self.assertIn(
            "KERNEL_SRC lp_norm_reduce.cpp", (OP / "CMakeLists.txt").read_text()
        )
        self.assertIn(
            '.ExtendCfgInfo("opFile.value", "lp_norm_reduce")',
            (OP / "op_host/lp_norm_reduce_def.cpp").read_text(),
        )

    def test_smoke_metadata_and_branches(self):
        with (OP / "tests/st/smoke.csv").open(newline="") as f:
            cases = list(csv.DictReader(f))
        self.assertEqual(len(cases), len({r["testcase_name"] for r in cases}))
        orders, dtypes = set(), set()
        for row in cases:
            with self.subTest(case=row["testcase_name"]):
                shape = ast.literal_eval(row["input_shapes"])[0]
                target = ast.literal_eval(row["output_shapes"])[0]
                attrs = ast.literal_eval(row["attributes"])
                value = ast.literal_eval(row["input_data_ranges"])[0][0]
                x = np.full(shape, value, dtype=np.float64)
                y = GOLDEN.LpNormReduceTestSpec.golden(x, **attrs)[0]
                self.assertEqual(y.shape, target)
                self.assertEqual(row["input_dtypes"], row["output_dtypes"])
                self.assertTrue(np.all(np.isfinite(y)))
                orders.add(attrs["p"])
                dtypes.update(ast.literal_eval(row["input_dtypes"]))
        self.assertEqual(orders, {0, 1, 2, 3, GOLDEN.P_INF, GOLDEN.P_NEG_INF})
        self.assertEqual(dtypes, {"float16", "bfloat16", "float32"})


if __name__ == "__main__":
    unittest.main()
