# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Invalid change lists must not turn the kernel UT job into a successful no-op."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/ci/check_kernel_ut.sh"
CI_SCRIPT = SCRIPT.parents[2] / ".gitcode/scripts/ut.sh"


class KernelUTFilelistTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "cmake").mkdir()
        self.variables = self.root / "cmake/variables.cmake"
        self.variables.write_text(
            'set(OP_CATEGORY_LIST "activation")\n', encoding="utf-8"
        )

    def invoke(self, *arguments):
        return subprocess.run(
            ["bash", str(SCRIPT), *map(str, arguments)],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
        )

    def write_list(self, contents="scripts/ci/check_kernel_ut.sh\n"):
        path = self.root / "pr_filelist.txt"
        path.write_text(contents, encoding="utf-8")
        return path

    def assert_failure_names_path(self, result, path):
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(str(path.resolve()), result.stderr)
        self.assertNotIn("[EXECUTE_COMMAND]", result.stdout)

    def invoke_ci(self):
        scripts = self.root / "scripts/ci"
        scripts.mkdir(parents=True)
        shutil.copy2(SCRIPT, scripts / SCRIPT.name)
        tools = self.root / "tools"
        tools.mkdir()
        for name, body in (
            ("gcc", "printf '%s\\n' 'gcc (GCC) 14.2.0'\n"),
            ("sudo", "exit 1\n"),
            ("rm", "echo 'Unexpected system setup command' >&2; exit 97\n"),
            ("ln", "echo 'Unexpected system setup command' >&2; exit 97\n"),
        ):
            executable = tools / name
            executable.write_text("#!/bin/sh\n" + body, encoding="utf-8")
            executable.chmod(0o755)
        result = subprocess.run(
            ["bash", str(CI_SCRIPT)],
            cwd=self.root,
            env={
                "PATH": str(tools) + os.pathsep + os.defpath,
                "WORKSPACE": str(self.root),
                "TARGET_BRANCH": "master",
                "ut_type": "opkernel",
                "ATOMGIT_OUTPUT": str(self.root / "job-output.txt"),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotIn("Unexpected system setup command", result.stderr)
        return result

    def test_missing_explicit_list_fails_with_its_path(self):
        path = self.root / "changed.txt"
        self.assert_failure_names_path(self.invoke(path), path)

    def test_directory_list_fails_with_its_path(self):
        path = self.root / "changed.txt"
        path.mkdir()
        self.assert_failure_names_path(self.invoke(path), path)

    def test_missing_default_list_fails_with_its_path(self):
        self.assert_failure_names_path(self.invoke(), self.root / "pr_filelist.txt")

    def test_missing_parent_list_fails_with_its_path(self):
        path = self.root / "missing-parent/changed.txt"
        self.assert_failure_names_path(self.invoke(path), path)

    def test_valid_lists_without_kernel_changes_succeed(self):
        for contents in ("", "docs/zh/install/compile.md\n"):
            with self.subTest(contents=contents):
                path = self.write_list(contents)
                result = self.invoke(path)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn("[EXECUTE_COMMAND]", result.stdout)

    def test_missing_category_file_fails(self):
        path = self.write_list()
        self.variables.unlink()
        self.assert_failure_names_path(self.invoke(path), self.variables)

    def test_missing_or_empty_categories_fail(self):
        path = self.write_list()
        for contents in (
            "# no categories\n",
            'set(OP_CATEGORY_LIST "")\n',
            'set(OP_CATEGORY_LIST "   ")\n',
        ):
            with self.subTest(contents=contents):
                self.variables.write_text(contents, encoding="utf-8")
                result = self.invoke(path)
                self.assert_failure_names_path(result, self.variables)
                self.assertIn("OP_CATEGORY_LIST", result.stderr)

    def test_ci_rejects_missing_list_before_skipping_ut(self):
        result = self.invoke_ci()
        self.assert_failure_names_path(result, self.root / "pr_filelist.txt")
        self.assertFalse((self.root / "job-output.txt").exists())

    def test_ci_propagates_kernel_script_failure_through_tee(self):
        self.write_list()
        self.variables.unlink()
        result = self.invoke_ci()
        self.assert_failure_names_path(result, self.variables)
        self.assertFalse((self.root / "job-output.txt").exists())

    def test_ci_valid_non_kernel_changes_succeed(self):
        self.write_list()
        result = self.invoke_ci()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ut_process=ut_cov", (self.root / "job-output.txt").read_text())

    def test_ci_documentation_changes_still_skip_ut(self):
        self.write_list("docs/zh/install/compile.md\n")
        result = self.invoke_ci()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("skip ut", result.stdout)


if __name__ == "__main__":
    unittest.main()
