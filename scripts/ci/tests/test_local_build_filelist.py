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


class TestLocalBuildFilelist(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nn-local-filelist-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        ci = self.root / "scripts/ci"
        ci.mkdir(parents=True)
        shutil.copyfile(SCRIPT, ci / "local_build.sh")
        (self.root / "build.sh").write_text(
            "#!/bin/bash\necho build >> calls.log\n", encoding="utf-8"
        )
        (ci / "check_kernel_ut.sh").write_text(
            "#!/bin/bash\necho kernel >> calls.log\n", encoding="utf-8"
        )
        (ci / "check_experimental_pkg.sh").write_text(
            "#!/bin/bash\nexit 0\n", encoding="utf-8"
        )
        fakebin = self.root / "fakebin"
        fakebin.mkdir()
        fakegit = fakebin / "git"
        fakegit.write_text(
            """#!/bin/bash
echo "$*" >> git_calls.log
case "$1 $2" in
  'remote ') echo origin ;;
  'remote get-url') echo https://gitcode.com/cann/ops-nn.git ;;
  'fetch '*|'rev-parse --verify') exit 0 ;;
  'merge-base '*) echo base ;;
  'rev-parse '*) echo head ;;
  'diff '*) printf '%s\\n' "$FAKE_CHANGES" ;;
  *) exit 1 ;;
esac
""",
            encoding="utf-8",
        )
        fakegit.chmod(0o755)
        self.env = os.environ.copy()
        self.env.pop("BASE_BRANCH_NAME", None)
        self.env["PATH"] = str(fakebin) + os.pathsep + self.env.get("PATH", "")
        self.env["FAKE_CHANGES"] = ""

    def run_local(self, *args):
        return subprocess.run(
            [
                BASH,
                "-c",
                'export PATH="$PWD/fakebin:$PATH"; '
                'exec bash scripts/ci/local_build.sh "$@"',
                "--",
                "-u",
                *args,
            ],
            cwd=self.root,
            env=self.env,
            text=True,
            capture_output=True,
        )

    def test_missing_user_file_fails_without_git(self):
        result = self.run_local("-f", "missing.txt")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Cannot read filelist", result.stderr)
        self.assertFalse((self.root / "git_calls.log").exists())
        self.assertFalse((self.root / "calls.log").exists())

    def test_directory_is_not_a_filelist(self):
        (self.root / "dir").mkdir()
        result = self.run_local("--file", "dir")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.root / "git_calls.log").exists())

    def test_empty_user_file_does_not_replace_requested_changes(self):
        (self.root / "empty.txt").touch()
        result = self.run_local("-f", "empty.txt")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.root / "git_calls.log").exists())
        self.assertFalse((self.root / "calls.log").exists())

    def test_nonempty_user_file_still_runs(self):
        (self.root / "changes.txt").write_text(
            "activation/foo/op_host/foo.cpp\n", encoding="utf-8"
        )
        result = self.run_local("-f", "changes.txt")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("build", (self.root / "calls.log").read_text(encoding="utf-8"))
        self.assertFalse((self.root / "git_calls.log").exists())

    def test_omitted_filelist_still_uses_git_diff(self):
        self.env["FAKE_CHANGES"] = "activation/foo/op_host/foo.cpp"
        result = self.run_local()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.root / "git_calls.log").exists())
        self.assertEqual(
            (self.root / "pr_filelist.txt").read_text(encoding="utf-8").strip(),
            "activation/foo/op_host/foo.cpp",
        )
        self.assertIn("build", (self.root / "calls.log").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
