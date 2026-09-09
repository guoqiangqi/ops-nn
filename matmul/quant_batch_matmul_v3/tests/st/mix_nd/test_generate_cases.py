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
"""Host-only checks of coverage, shape legality and deterministic replay."""

import ast
import csv
import itertools
import tempfile
import unittest
from pathlib import Path
from generate_cases import BATCHES, capabilities, generate
from check_coverage import assess
from generate_boundaries import generate as generate_boundaries


class CaseGenerationTest(unittest.TestCase):
    def test_full_capability_matrix_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = generate(root / "a", 17)
            b = generate(root / "b", 17)
            self.assertEqual(a, b)
            expected = {
                tuple(c[k] for k in ("scene", "a", "b", "out", "scale", "bias"))
                + (ta, tb)
                for c in capabilities()
                for ta, tb in itertools.product((False, True), repeat=2)
            }
            actual = {
                tuple(
                    c[k]
                    for k in (
                        "scene",
                        "a",
                        "b",
                        "out",
                        "scale",
                        "bias",
                        "transpose_a",
                        "transpose_b",
                    )
                )
                for c in a["cases"]
            }
            self.assertEqual(expected, actual)
            self.assertEqual(len({c["case_id"] for c in a["cases"]}), len(a["cases"]))
            for api in ("kernel", "aclnn"):
                with (root / "a" / f"ttk_{api}_mix_nd.csv").open(encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), len(a["cases"]))
                for row in rows:
                    self.assertNotIn(None, row)
                    ast.literal_eval(row["attributes"])
            for scene in {c["scene"] for c in a["cases"]}:
                actual_batches = {
                    (tuple(c["batch_a"]), tuple(c["batch_b"]))
                    for c in a["cases"]
                    if c["scene"] == scene
                }
                self.assertTrue(set(BATCHES) <= actual_batches)

    def test_missing_and_fallback_results_never_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = generate(Path(tmp), 4)
            report = assess(manifest, [])
            self.assertFalse(report["functional_routes_passed"])
            self.assertEqual(len(report["failures"]), len(manifest["cases"]))
            evidence = [
                dict(
                    case_id=c["case_id"],
                    precision_status="PASS",
                    api_level=0,
                    kernel_type=2,
                    batch_mode=0,
                    log_path="fixture-only.log",
                )
                for c in manifest["cases"]
            ]
            self.assertFalse(assess(manifest, evidence)["functional_routes_passed"])

    def test_boundary_suites_are_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            negative, neighbors = generate_boundaries(Path(tmp), 4)
            self.assertEqual(len(negative), 9)
            self.assertEqual(len(neighbors), 16)
            self.assertTrue(
                all(c["expected_stage"] == "host_validation" for c in negative)
            )
            self.assertTrue(all(c["expected_routes"] == ["CUBE"] for c in neighbors))

    def test_shapes_scope_budget_and_rotating_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = generate(Path(tmp) / "a", 91)
            b = generate(Path(tmp) / "b", 92)
            self.assertNotEqual(
                [c["mnk"] for c in a["cases"]], [c["mnk"] for c in b["cases"]]
            )
            for c in a["cases"]:
                x1, x2, s2, offset, bias, s1 = c["input_shapes"]
                m, n, k = c["mnk"]
                self.assertEqual(x1[-2:], (k, m) if c["transpose_a"] else (m, k))
                self.assertEqual(x2[-2:], (n, k) if c["transpose_b"] else (k, n))
                self.assertEqual(s2, (n,) if c["mode"].endswith("C") else (1,))
                self.assertIsNone(offset)
                if c["a"] != "int8" and c["mode"].startswith("K"):
                    self.assertGreater(m, 1)
                if c["mode"].endswith("C"):
                    self.assertGreater(n, 1)
                if c["mode"] in ("DEFAULT-T", "T-T"):
                    self.assertIsNotNone(bias)
                self.assertNotIn("N3", c["expected_routes"])


if __name__ == "__main__":
    unittest.main()
