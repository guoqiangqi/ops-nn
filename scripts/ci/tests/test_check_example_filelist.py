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


SCRIPT = Path(__file__).parents[1] / "check_example.sh"
BASH = os.environ.get("BASH", "bash")


class TestExampleChangeList(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nn-example-filelist-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "check.sh").write_bytes(SCRIPT.read_bytes())
        (self.root / "cmake").mkdir()
        (self.root / "cmake/variables.cmake").write_text(
            'set(OP_CATEGORY_LIST "activation")\n', encoding="utf-8"
        )
        vendor = self.root / "fake-ascend/opp/vendors"
        vendor.mkdir(parents=True)
        self.assertEqual(vendor.resolve().parents[2], self.root.resolve())
        self.env = os.environ.copy()
        self.env["ASCEND_HOME_PATH"] = str(self.root / "fake-ascend").replace("\\", "/")

    def run_check(self, *args):
        return subprocess.run(
            [BASH, "check.sh", *args],
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
        )

    def test_missing_default_file_fails(self):
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot read change list", result.stderr)
        self.assertNotIn("All examples executed successfully", result.stdout)

    def test_missing_explicit_file_fails(self):
        result = self.run_check("missing.txt")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing.txt", result.stderr)

    def test_directory_is_not_a_change_list(self):
        result = self.run_check("cmake")
        self.assertNotEqual(result.returncode, 0)

    def test_existing_empty_file_is_valid(self):
        (self.root / "pr_filelist.txt").write_text("", encoding="utf-8")
        self.assertEqual(self.run_check().returncode, 0)

    def test_document_only_change_is_skipped(self):
        (self.root / "pr_filelist.txt").write_text("docs/readme.md\n", encoding="utf-8")
        self.assertEqual(self.run_check().returncode, 0)


if __name__ == "__main__":
    unittest.main()
