#!/usr/bin/env python3
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "util" / "merge_aicpu_info_json.sh"
BASH = os.environ.get("BASH_EXECUTABLE", "bash")


class MergeAicpuJsonTest(unittest.TestCase):
    def test_input_is_output_is_not_deleted(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "input.json"
            first.write_text('{"OpA": {}}', encoding="utf-8")
            result = subprocess.run(
                [BASH, str(SCRIPT), str(ROOT), str(first), str(first)],
                capture_output=True,
                text=True,
                errors="replace",
            )
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(json.loads(first.read_text(encoding="utf-8")), {"OpA": {}})

    def test_missing_output_directory_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "input.json"
            first.write_text('{"OpA": {}}', encoding="utf-8")
            result = subprocess.run(
                [
                    BASH,
                    str(SCRIPT),
                    str(ROOT),
                    str(root / "missing" / "out.json"),
                    str(first),
                ],
                capture_output=True,
                text=True,
                errors="replace",
            )
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("cp:", result.stderr)

    def test_single_input_in_path_with_spaces(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "path with spaces"
            root.mkdir()
            first = root / "input.json"
            output = root / "output.json"
            first.write_text('{"OpA": {}}', encoding="utf-8")
            result = subprocess.run(
                [BASH, str(SCRIPT), str(ROOT), str(output), str(first)],
                capture_output=True,
                text=True,
                errors="replace",
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8")), {"OpA": {}}
            )

    def test_multiple_inputs_in_path_with_spaces(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "path with spaces"
            util = root / "tool root" / "scripts" / "util"
            util.mkdir(parents=True)
            for name in ("insert_op_info.py", "const_var.py"):
                shutil.copyfile(ROOT / "scripts" / "util" / name, util / name)
            first = root / "first.json"
            second = root / "second.json"
            output = root / "output.json"
            first.write_text('{"OpA": {}}', encoding="utf-8")
            second.write_text('{"OpB": {}}', encoding="utf-8")
            shim_dir = root / "bin"
            shim_dir.mkdir()
            shim = shim_dir / "python3"
            shim.write_text('#!/bin/sh\nexec "$TEST_PYTHON" "$@"\n', encoding="utf-8")
            shim.chmod(0o755)
            env = os.environ.copy()
            env["PATH"] = str(shim_dir) + os.pathsep + env["PATH"]
            env["TEST_PYTHON"] = sys.executable
            result = subprocess.run(
                [
                    BASH,
                    str(SCRIPT),
                    str(util.parents[1]),
                    str(output),
                    str(first),
                    str(second),
                ],
                capture_output=True,
                text=True,
                errors="replace",
                env=env,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(
                json.loads(output.read_text(encoding="utf-8")), {"OpA": {}, "OpB": {}}
            )


if __name__ == "__main__":
    unittest.main()
