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


SCRIPT = Path(__file__).parents[1] / "check_pkg.sh"
BASH = os.environ.get("BASH", "bash")


def bash_path(path):
    if os.name == "nt":
        return subprocess.check_output(
            [BASH, "-c", 'cygpath -u "$1"', "--", str(path)], text=True
        ).strip()
    return str(path)


class TestPackageChangeList(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nn-pkg-filelist-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "check.sh").write_bytes(SCRIPT.read_bytes())
        (self.root / "cmake").mkdir()
        (self.root / "cmake/variables.cmake").write_text(
            'set(OP_CATEGORY_LIST "activation")\n', encoding="utf-8"
        )
        (self.root / "workspace/single").mkdir(parents=True)
        (self.root / "workspace/single/old.run").write_text("stale", encoding="utf-8")
        self.env = os.environ.copy()
        self.env.update(
            WORKSPACE=bash_path(self.root / "workspace"), ASCEND_3RD_LIB_PATH="unused"
        )
        self.assertEqual((self.root / "build").resolve().parent, self.root.resolve())
        self.assertEqual(
            (self.root / "build_out").resolve().parent, self.root.resolve()
        )

    def run_check(self, *args):
        return subprocess.run(
            [BASH, "check.sh", *args],
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def assert_no_archive(self):
        self.assertFalse((self.root / "workspace/single.tar.gz").exists())

    def test_missing_default_file_fails_before_archiving(self):
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot read change list", result.stderr)
        self.assert_no_archive()

    def test_missing_explicit_file_fails_before_archiving(self):
        result = self.run_check("missing.txt")
        self.assertNotEqual(result.returncode, 0)
        self.assert_no_archive()

    def test_directory_is_not_a_change_list(self):
        self.assertNotEqual(self.run_check("cmake").returncode, 0)
        self.assert_no_archive()

    def test_existing_empty_file_preserves_behavior(self):
        (self.root / "pr_filelist.txt").write_text("", encoding="utf-8")
        self.assertEqual(self.run_check().returncode, 0)
        self.assertTrue((self.root / "workspace/single.tar.gz").exists())

    def test_document_only_change_preserves_behavior(self):
        (self.root / "pr_filelist.txt").write_text("docs/readme.md\n", encoding="utf-8")
        self.assertEqual(self.run_check().returncode, 0)
        self.assertTrue((self.root / "workspace/single.tar.gz").exists())

    def test_selected_operator_still_builds(self):
        examples = self.root / "activation/example_op/examples"
        examples.mkdir(parents=True)
        (examples / "test_aclnn_example.cpp").write_text("", encoding="utf-8")
        (self.root / "pr_filelist.txt").write_text(
            "activation/example_op/op_kernel/x.cpp\n", encoding="utf-8"
        )
        (self.root / "build.sh").write_text(
            "#!/bin/bash\nmkdir -p build_out\nprintf package > build_out/cann-ops-nn-example_op_linux-test.run\n",
            encoding="utf-8",
        )
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(
            (
                self.root / "workspace/single/cann-ops-nn-example_op_linux-test.run"
            ).exists()
        )


if __name__ == "__main__":
    unittest.main()
