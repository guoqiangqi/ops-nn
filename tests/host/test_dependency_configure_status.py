# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/util/dependency_parser.py"


@unittest.skipUnless(shutil.which("cmake"), "requires CMake")
class DependencyConfigureStatus(unittest.TestCase):
    def configure(self, fail):
        with tempfile.TemporaryDirectory(prefix="dependency configure ") as temp:
            repo = Path(temp)
            build = repo / "build"
            (build / "tmp").mkdir(parents=True)
            (build / "tmp/ops_config.txt").write_text(
                "OP_CATEGORY;activation;OP_NAME;demo\n", encoding="utf-8"
            )
            cmake = (
                "cmake_minimum_required(VERSION 3.16)\nproject(DependencyProbe NONE)\n"
            )
            cmake += 'if(NOT ASCEND_COMPILE_OPS STREQUAL "demo")\nmessage(FATAL_ERROR "wrong dependency list")\nendif()\n'
            if fail:
                cmake += 'message(FATAL_ERROR "dependency configure rejected")\n'
            (repo / "CMakeLists.txt").write_text(cmake, encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(SCRIPT), "--ops", "demo", "-p", str(build)],
                capture_output=True,
                text=True,
            )

    def test_failed_reconfigure_fails_cli(self):
        result = self.configure(True)
        self.assertIn("dependency configure rejected", result.stderr)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_successful_reconfigure_succeeds_cli(self):
        result = self.configure(False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
