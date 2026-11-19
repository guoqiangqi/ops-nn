#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "check_experimental_pkg.sh"
BASH = os.environ.get("BASH", "bash")


class TestExperimentalPackageStatus(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nn-experimental-pkg-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "check.sh").write_bytes(SCRIPT.read_bytes())
        (self.root / "pr_filelist.txt").write_text(
            "experimental/activation/example_op/x.cpp\n", encoding="utf-8"
        )
        mockbin = self.root / "mockbin"
        mockbin.mkdir()
        self.make_executable(
            mockbin / "cmake", 'printf called > ../cmake-called\nexit "$CMAKE_STATUS"\n'
        )
        self.make_executable(
            mockbin / "python3",
            'printf called > parser-called\necho "$PARSER_OUTPUT"\nexit "$PARSER_STATUS"\n',
        )
        self.make_executable(
            self.root / "build.sh",
            'printf called > build-called\nexit "$BUILD_STATUS"\n',
        )
        mirror = self.root / "scripts/torch_extension/build_torch_extension.sh"
        mirror.parent.mkdir(parents=True)
        self.make_executable(mirror, "printf called > mirror-called\nexit 0\n")
        self.env = os.environ.copy()
        self.env.update(
            PATH=str(mockbin) + os.pathsep + self.env["PATH"],
            CMAKE_STATUS="0",
            PARSER_STATUS="0",
            PARSER_OUTPUT="example_op:",
            BUILD_STATUS="0",
        )
        self.assertEqual(
            (self.root / "build/CMakeCache.txt").resolve().parent.parent,
            self.root.resolve(),
        )

    def make_executable(self, path, body):
        path.write_text("#!/bin/bash\n" + body, encoding="utf-8")
        path.chmod(0o755)

    def run_check(self):
        return subprocess.run(
            [BASH, "check.sh"],
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
        )

    def test_failed_configuration_stops_before_parser(self):
        self.env["CMAKE_STATUS"] = "19"
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("preconfiguration failed", result.stderr)
        self.assertFalse((self.root / "parser-called").exists())
        self.assertFalse((self.root / "build-called").exists())

    def test_successful_package_runs(self):
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.root / "build-called").exists())

    def test_package_failure_remains_nonzero(self):
        self.env["BUILD_STATUS"] = "23"
        self.assertNotEqual(self.run_check().returncode, 0)

    def test_parser_failure_remains_nonzero(self):
        self.env["PARSER_STATUS"] = "17"
        self.assertNotEqual(self.run_check().returncode, 0)
        self.assertFalse((self.root / "build-called").exists())

    def test_empty_selection_is_skipped(self):
        self.env["PARSER_OUTPUT"] = ":"
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.root / "build-called").exists())

    def test_mirror_update_still_runs_extension(self):
        self.env["PARSER_OUTPUT"] = ":"
        (self.root / "pr_filelist.txt").write_text(
            "scripts/ci/mirror_update_time.txt\n", encoding="utf-8"
        )
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.root / "mirror-called").exists())


if __name__ == "__main__":
    unittest.main()
