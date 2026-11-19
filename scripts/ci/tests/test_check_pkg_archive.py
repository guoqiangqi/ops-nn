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
import tarfile
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "check_pkg.sh"
BASH = os.environ.get("BASH", "bash")


class TestPackageArchiveStatus(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nn-pkg-archive-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "check.sh").write_bytes(SCRIPT.read_bytes())
        (self.root / "cmake").mkdir()
        (self.root / "cmake/variables.cmake").write_text(
            'set(OP_CATEGORY_LIST "activation")\n', encoding="utf-8"
        )
        (self.root / "pr_filelist.txt").write_text("", encoding="utf-8")
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.env = os.environ.copy()
        self.env["WORKSPACE"] = str(self.workspace).replace("\\", "/")

    def run_check(self):
        return subprocess.run(
            [BASH, "check.sh"],
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def test_missing_archive_input_fails(self):
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("package archive creation failed", result.stderr)

    def test_archive_path_that_is_directory_fails(self):
        (self.workspace / "single").mkdir()
        (self.workspace / "single.tar.gz").mkdir()
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("package archive creation failed", result.stderr)

    def test_successful_archive_remains_readable(self):
        (self.workspace / "single").mkdir()
        (self.workspace / "single/example.run").write_text("package", encoding="utf-8")
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with tarfile.open(self.workspace / "single.tar.gz", "r:gz") as archive:
            self.assertIn("single/example.run", archive.getnames())


if __name__ == "__main__":
    unittest.main()
