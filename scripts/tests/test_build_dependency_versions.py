#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SOURCE = Path(__file__).parents[2] / "scripts/check_build_dependencies.py"
SPEC = importlib.util.spec_from_file_location("check_build_dependencies", SOURCE)
VERSIONS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERSIONS)


class BuildDependencyVersionsTest(unittest.TestCase):
    def test_exact_version_checks_nonzero_trailing_components(self):
        for installed, required in (
            ("9.2.0", "9.2.0.1"),
            ("9.2.0.1", "9.2.0"),
            ("9.2", "9.2.1"),
        ):
            with self.subTest(installed=installed, required=required):
                self.assertFalse(VERSIONS.check_build_dep_item(installed, required))

    def test_zero_padding_and_range_comparisons_remain_consistent(self):
        for installed, required in (
            ("9.2", "9.2.0"),
            ("9.2.0", "9.2"),
            ("9.2.0", ">=9.2"),
            ("9.2.1", ">9.2"),
            ("9.2", "<9.2.1"),
        ):
            with self.subTest(installed=installed, required=required):
                self.assertTrue(VERSIONS.check_build_dep_item(installed, required))

    def test_cli_rejects_an_unmet_exact_dependency(self):
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp) / "share/info/demo"
            package.mkdir(parents=True)
            (package / "version.info").write_text("Version=9.2.0\n", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(SOURCE), temp, "demo", "9.2.0.1"],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Check build dependency failed", result.stderr)


if __name__ == "__main__":
    unittest.main()
