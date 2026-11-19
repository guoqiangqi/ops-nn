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


def bash_path(path):
    if os.name == "nt":
        return subprocess.check_output(
            [BASH, "-c", 'cygpath -u "$1"', "--", str(path)], text=True
        ).strip()
    return str(path)


class TestExamplePackageInstallation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nn-example-check-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "check.sh").write_bytes(SCRIPT.read_bytes())
        (self.root / "cmake").mkdir()
        (self.root / "cmake/variables.cmake").write_text(
            'set(OP_CATEGORY_LIST "activation")\n', encoding="utf-8"
        )
        example = self.root / "activation/example_op/examples/test_aclnn_example.cpp"
        example.parent.mkdir(parents=True)
        example.write_text("", encoding="utf-8")
        (self.root / "pr_filelist.txt").write_text(
            "activation/example_op/op_kernel/example.cpp\n", encoding="utf-8"
        )
        (self.root / "single").mkdir()
        vendor = self.root / "fake-ascend/opp/vendors"
        vendor.mkdir(parents=True)
        self.assertEqual(vendor.resolve().parents[2], self.root.resolve())
        (self.root / "build.sh").write_text(
            '#!/bin/bash\nprintf called > build-called\nexit "$BUILD_STATUS"\n',
            encoding="utf-8",
        )
        self.env = os.environ.copy()
        self.env.update(
            ASCEND_HOME_PATH=bash_path(self.root / "fake-ascend"),
            ASCEND_3RD_LIB_PATH="unused",
            BUILD_STATUS="0",
        )

    def installer(self, status):
        path = self.root / "single/cann-ops-nn-example_op_linux-test.run"
        path.write_text(
            f"#!/bin/bash\nprintf called > installer-called\necho installer-ran\nexit {status}\n",
            encoding="utf-8",
        )
        path.chmod(0o755)

    def uninstaller(self, status):
        path = self.root / "fake-ascend/opp/vendors/old_vendor/scripts/uninstall.sh"
        path.parent.mkdir(parents=True)
        path.write_text(
            f"#!/bin/bash\nprintf called > uninstall-called\nexit {status}\n",
            encoding="utf-8",
        )

    def run_check(self):
        return subprocess.run(
            [BASH, "check.sh"],
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
        )

    def test_failed_install_stops_before_example(self):
        self.installer(23)
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("package installation failed", result.stderr)
        self.assertFalse((self.root / "build-called").exists())
        self.assertNotIn("All examples executed successfully", result.stdout)

    def test_missing_installer_stops_before_example(self):
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "build-called").exists())

    def test_successful_install_runs_example(self):
        self.installer(0)
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.root / "build-called").exists())

    def test_failed_example_still_fails(self):
        self.installer(0)
        self.env["BUILD_STATUS"] = "17"
        self.assertNotEqual(self.run_check().returncode, 0)
        self.assertTrue((self.root / "build-called").exists())

    def test_failed_uninstall_stops_before_new_install(self):
        self.uninstaller(23)
        self.installer(0)
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("package uninstall failed", result.stderr)
        self.assertTrue((self.root / "uninstall-called").exists())
        self.assertFalse((self.root / "installer-called").exists())
        self.assertFalse((self.root / "build-called").exists())

    def test_successful_uninstall_continues(self):
        self.uninstaller(0)
        self.installer(0)
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.root / "uninstall-called").exists())
        self.assertTrue((self.root / "installer-called").exists())
        self.assertTrue((self.root / "build-called").exists())


if __name__ == "__main__":
    unittest.main()
