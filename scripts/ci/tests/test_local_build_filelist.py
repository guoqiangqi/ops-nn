#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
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


class TestLocalBuildFileList(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nn-local-build-filelist-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        ci = self.root / "scripts/ci"
        ci.mkdir(parents=True)
        shutil.copyfile(SCRIPT, ci / "local_build.sh")

    def run_local(self, *args):
        return subprocess.run(
            [BASH, "scripts/ci/local_build.sh", *args],
            cwd=self.root,
            text=True,
            capture_output=True,
        )

    def test_missing_explicit_file_fails_instead_of_using_git_diff(self):
        result = self.run_local("-f", "missing.txt")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not exist or is not a readable file", result.stdout)
        self.assertNotIn("Detected Remote", result.stdout)

    def test_empty_explicit_file_is_a_successful_noop(self):
        (self.root / "empty.txt").touch()

        result = self.run_local("--file", "empty.txt")

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("is empty; no files to test", result.stdout)
        self.assertNotIn("Detected Remote", result.stdout)

    def test_directory_is_rejected_as_an_explicit_file(self):
        (self.root / "changes").mkdir()

        result = self.run_local("-f", "changes")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("does not exist or is not a readable file", result.stdout)
        self.assertNotIn("Detected Remote", result.stdout)

    def test_nonempty_explicit_file_is_used(self):
        (self.root / "changes.txt").write_text(
            "activation/foo/op_host/foo.cpp\n", encoding="utf-8"
        )
        (self.root / "build.sh").write_text(
            "#!/bin/bash\nprintf '%s\\n' \"$*\" >> build_calls.log\n", encoding="utf-8"
        )
        (self.root / "scripts/ci/check_experimental_pkg.sh").write_text(
            "#!/bin/bash\nexit 0\n", encoding="utf-8"
        )

        result = self.run_local("-u", "-f", "changes.txt")

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Using custom file: changes.txt", result.stdout)
        self.assertIn("Total: 1 files", result.stdout)
        calls = (self.root / "build_calls.log").read_text(encoding="utf-8").splitlines()
        self.assertTrue(any("--ophost" in call for call in calls), calls)
        self.assertTrue(any("--opapi" in call for call in calls), calls)


if __name__ == "__main__":
    unittest.main()
