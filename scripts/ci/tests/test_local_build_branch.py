#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "local_build.sh"
BASH = os.environ.get("BASH", "bash")


class TestLocalBuildBranch(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nn-local-build-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        ci = self.root / "scripts/ci"
        ci.mkdir(parents=True)
        shutil.copyfile(SCRIPT, ci / "local_build.sh")
        (self.root / "build.sh").write_text(
            "#!/bin/bash\nprintf 'build %s\\n' \"$*\" >> calls.log\n", encoding="utf-8"
        )
        (ci / "check_kernel_ut.sh").write_text(
            "#!/bin/bash\nprintf 'kernel %s\\n' \"$*\" >> calls.log\n", encoding="utf-8"
        )
        (ci / "check_experimental_pkg.sh").write_text(
            "#!/bin/bash\nprintf 'experimental %s\\n' \"$*\" >> calls.log\n",
            encoding="utf-8",
        )
        (self.root / "changes.txt").write_text(
            "activation/foo/op_host/foo.cpp\n", encoding="utf-8"
        )
        self.env = os.environ.copy()
        self.env.pop("BASE_BRANCH_NAME", None)

    def run_local(self, *args):
        result = subprocess.run(
            [BASH, "scripts/ci/local_build.sh", "-u", *args],
            cwd=self.root,
            env=self.env,
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return (self.root / "calls.log").read_text(encoding="utf-8").splitlines()

    def assert_master_tests(self, calls):
        self.assertTrue(any("--ophost" in call for call in calls), calls)
        self.assertTrue(any("--opapi" in call for call in calls), calls)
        self.assertTrue(any("--opgraph" in call for call in calls), calls)
        self.assertTrue(any(call.startswith("kernel ") for call in calls), calls)

    def test_short_file_option_runs_master_tests(self):
        self.assert_master_tests(self.run_local("-f", "changes.txt"))

    def test_long_file_option_runs_master_tests(self):
        self.assert_master_tests(self.run_local("--file", "changes.txt"))

    def test_explicit_non_master_preserves_existing_gate(self):
        self.env["BASE_BRANCH_NAME"] = "release"
        calls = self.run_local("-f", "changes.txt")
        self.assertTrue(any("--ophost" in call for call in calls), calls)
        self.assertFalse(any("--opgraph" in call for call in calls), calls)
        self.assertFalse(any(call.startswith("kernel ") for call in calls), calls)


if __name__ == "__main__":
    unittest.main()
