#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import subprocess
import sys
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[2] / "scripts/ci/ops_test_util.py"


@pytest.mark.parametrize(
    ("definition", "returncode", "diagnostic"),
    [
        ("def test_value(self): pass", 0, "Ran 1 test"),
        (
            "def test_value(self): self.fail('assertion was executed')",
            1,
            "assertion was executed",
        ),
        ("pass", 1, "No unittest cases ran"),
        (
            "@unittest.skip('no device')\n    def test_value(self): pass",
            77,
            "skipped=1",
        ),
        (
            "def test_value(self): self.skipTest('no device')\n    def test_ok(self): pass",
            0,
            "skipped=1",
        ),
        (
            "def test_value(self): self.skipTest('no device')\n    def test_bad(self): self.fail()",
            1,
            "failures=1",
        ),
        (
            "@classmethod\n    def setUpClass(cls): raise unittest.SkipTest('no device')\n    def test_value(self): pass",
            77,
            "skipped=1",
        ),
        (
            "def test_value(self):\n        with self.subTest(): self.skipTest('unavailable')\n        with self.subTest(): pass",
            0,
            "skipped=1",
        ),
        (
            "def test_value(self):\n        with self.subTest(): self.skipTest('unavailable')",
            77,
            "skipped=1",
        ),
    ],
)
def test_run_selected_file_without_main(tmp_path, definition, returncode, diagnostic):
    selected = tmp_path / "test_ge_selected.py"
    selected.write_text(
        f"import unittest\nclass Checks(unittest.TestCase):\n    {definition}\n"
    )
    (tmp_path / "test_ge_unrelated.py").write_text(
        "raise RuntimeError('unexpected import')\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--action=run_ge_suite",
            "--suite_file",
            str(selected),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == returncode, result.stderr
    assert diagnostic in result.stderr
    assert "unexpected import" not in result.stderr


def test_skipped_suite_summary(tmp_path):
    suite = tmp_path / "test_ge_module_skip.py"
    suite.write_text("import unittest\nraise unittest.SkipTest('no device')\n")
    result = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--action=run_ge_suite",
            "--suite_file",
            str(suite),
        ]
    )
    assert result.returncode == 77

    summary = tmp_path / "e2e_summary.csv"
    summary.write_text(
        "op_name,testcase_name,test_type,result_csv,status\nop,suite,e2e,result.csv,SKIP\n"
    )
    command = [
        sys.executable,
        str(RUNNER),
        "--action=print_table",
        "--log_path",
        str(tmp_path),
    ]
    output = subprocess.check_output(command, text=True)
    assert "SKIPPED:   1" in output
    assert "FAILED:   0" in output
    assert "PASS RATE: N/A" in output

    with summary.open("a") as stream:
        stream.write("op,passing,e2e,result.csv,PASS\nop,failing,e2e,result.csv,FAIL\n")
    output = subprocess.check_output(command, text=True)
    assert "PASS RATE: 50.00%" in output
