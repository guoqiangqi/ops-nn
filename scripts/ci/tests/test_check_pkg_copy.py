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
        return subprocess.check_output([BASH, "-c", 'cygpath -u "$1"', "--", str(path)], text=True).strip()
    return str(path)


class TestPackageStagingStatus(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nn-pkg-copy-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "check.sh").write_bytes(SCRIPT.read_bytes())
        (self.root / "cmake").mkdir()
        (self.root / "cmake/variables.cmake").write_text('set(OP_CATEGORY_LIST "activation")\n', encoding="utf-8")
        (self.root / "pr_filelist.txt").write_text("activation/example_op/op_kernel/x.cpp\n", encoding="utf-8")
        examples = self.root / "activation/example_op/examples"
        examples.mkdir(parents=True)
        (examples / "test_aclnn_example.cpp").write_text("", encoding="utf-8")
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.env = os.environ.copy()
        self.env.update(WORKSPACE=bash_path(self.workspace), ASCEND_3RD_LIB_PATH="unused")
        self.assertEqual((self.root / "build").resolve().parent, self.root.resolve())
        self.assertEqual((self.root / "build_out").resolve().parent, self.root.resolve())

    def build_script(self, produce_package, status=0):
        body = '#!/bin/bash\n'
        if produce_package:
            body += 'mkdir -p build_out\nprintf package > build_out/cann-ops-nn-example_op_linux-test.run\n'
        body += f'exit {status}\n'
        (self.root / "build.sh").write_text(body, encoding="utf-8")

    def run_check(self):
        return subprocess.run([BASH, "check.sh"], cwd=self.root, env=self.env,
                              capture_output=True, text=True, encoding="utf-8", errors="replace")

    def test_missing_new_package_fails_before_archiving_old(self):
        (self.workspace / "single").mkdir()
        (self.workspace / "single/old.run").write_text("stale", encoding="utf-8")
        self.build_script(False)
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot stage package", result.stderr)
        self.assertFalse((self.workspace / "single.tar.gz").exists())

    def test_unusable_staging_directory_fails(self):
        (self.workspace / "single").write_text("not a directory", encoding="utf-8")
        self.build_script(True)
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot create package staging directory", result.stderr)

    def test_new_package_is_staged_and_archived(self):
        self.build_script(True)
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.workspace / "single/cann-ops-nn-example_op_linux-test.run").is_file())
        self.assertTrue((self.workspace / "single.tar.gz").is_file())

    def test_build_failure_remains_nonzero(self):
        self.build_script(False, 23)
        self.assertNotEqual(self.run_check().returncode, 0)


if __name__ == "__main__":
    unittest.main()
