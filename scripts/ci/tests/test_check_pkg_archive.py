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
        self.root = Path(self.temp.name).resolve()
        self.assertTrue(self.root.is_relative_to(Path(tempfile.gettempdir()).resolve()))
        self.assertEqual((self.root / "build").resolve().parent, self.root)
        self.assertEqual((self.root / "build_out").resolve().parent, self.root)
        (self.root / "check.sh").write_bytes(SCRIPT.read_bytes())
        (self.root / "cmake").mkdir()
        (self.root / "cmake/variables.cmake").write_text(
            'set(OP_CATEGORY_LIST "activation")\n', encoding="utf-8"
        )
        (self.root / "pr_filelist.txt").write_text(
            "scripts/ci/check_pkg.sh\n", encoding="utf-8"
        )
        (self.root / "build.sh").write_text(
            "#!/bin/bash\nmkdir -p build_out\nprintf package > build_out/cann-ops-nn-demo_linux.run\n",
            encoding="utf-8",
        )
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        (self.root / "bin").mkdir()
        self.env = os.environ.copy()
        shell_root = subprocess.check_output(
            [BASH, "-c", "pwd -P"], cwd=self.root, text=True
        ).strip()
        self.env["WORKSPACE"] = shell_root + "/workspace"
        self.env["TEST_BIN"] = shell_root + "/bin"

    def select_operator(self, with_example=True):
        operator = self.root / "activation/demo"
        operator.mkdir(parents=True)
        if with_example:
            (operator / "examples").mkdir()
            (operator / "examples/test_aclnn_demo.cpp").write_text("", encoding="utf-8")
        (self.root / "pr_filelist.txt").write_text(
            "activation/demo/op_host/demo.cpp\n", encoding="utf-8"
        )

    def run_check(self):
        return subprocess.run(
            [BASH, "-c", 'PATH="$TEST_BIN:$PATH" exec bash check.sh'],
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def test_no_selected_operator_and_no_archive_input_succeeds(self):
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.workspace / "single.tar.gz").exists())

    def test_existing_archive_input_is_preserved_without_selected_operator(self):
        (self.workspace / "single").mkdir()
        (self.workspace / "single/stale.run").write_text("old", encoding="utf-8")
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.workspace / "single.tar.gz").is_file())

    def test_selected_operator_without_example_still_builds(self):
        self.select_operator(with_example=False)
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.root / "build_out/cann-ops-nn-demo_linux.run").exists())
        self.assertFalse((self.workspace / "single.tar.gz").exists())

    def test_unavailable_staging_directory_fails(self):
        self.select_operator()
        wrapper = self.root / "bin/mkdir"
        wrapper.write_text(
            '#!/bin/bash\nif [[ "$2" == "$WORKSPACE/single" ]]; then exit 1; fi\nexec /usr/bin/mkdir "$@"\n',
            encoding="utf-8",
        )
        wrapper.chmod(0o755)
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)

    def test_archive_path_that_is_directory_fails(self):
        self.select_operator()
        (self.workspace / "single.tar.gz").mkdir()
        result = self.run_check()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("package archive creation failed", result.stderr)

    def test_successful_archive_remains_readable(self):
        self.select_operator()
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with tarfile.open(self.workspace / "single.tar.gz", "r:gz") as archive:
            self.assertIn("single/cann-ops-nn-demo_linux.run", archive.getnames())


if __name__ == "__main__":
    unittest.main()
