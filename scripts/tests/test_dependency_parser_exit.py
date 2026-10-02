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

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).parents[2] / "scripts/util/dependency_parser.py"


@unittest.skipUnless(shutil.which("cmake"), "CMake is required for CLI regressions")
class DependencyParserExitTest(unittest.TestCase):
    def run_project(self, cmake_body):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            build = project / "build"
            (build / "tmp").mkdir(parents=True)
            (build / "tmp/ops_config.txt").write_text(
                "OP_CATEGORY;activation;OP_NAME;demo;DEPENDENCIES\n", encoding="utf-8"
            )
            (project / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.16)\n"
                "project(DependencyExit NONE)\n" + cmake_body,
                encoding="utf-8",
            )
            return subprocess.run(
                [sys.executable, str(SCRIPT), "--ops", "demo", "--path", str(build)],
                capture_output=True,
                text=True,
                check=False,
            )

    def test_failed_cmake_configuration_is_a_cli_failure(self):
        result = self.run_project('message(FATAL_ERROR "dependency-regression-stop")\n')
        self.assertIn("dependency-regression-stop", result.stderr)
        self.assertNotEqual(result.returncode, 0)

    def test_successful_cmake_configuration_still_returns_zero(self):
        result = self.run_project("")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Configuring done", result.stdout)


if __name__ == "__main__":
    unittest.main()
