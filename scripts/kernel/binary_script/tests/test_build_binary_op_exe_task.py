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


SCRIPT = Path(__file__).parents[1] / "build_binary_op_exe_task.sh"
BASH = os.environ.get("BASH", "bash")


class TestBuildBinaryTask(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nn-task-status-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "task.sh").write_bytes(SCRIPT.read_bytes())
        (self.root / "build_env.sh").write_text(
            "OPC_TASK_NAME=commands.txt\n", encoding="utf-8"
        )
        (self.root / "build/opc_cmd").mkdir(parents=True)

    def commands(self, value):
        (self.root / "build/opc_cmd/commands.txt").write_text(value, encoding="utf-8")

    def run_task(self, index):
        return subprocess.run(
            [BASH, "task.sh", "build", index],
            cwd=self.root,
            capture_output=True,
            text=True,
        )

    def test_missing_command_file_fails(self):
        result = self.run_task("1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("command file does not exist", result.stderr)

    def test_invalid_task_ids_fail(self):
        self.commands("echo test.json_1\n")
        for index in ("0", "-1", "abc"):
            with self.subTest(index=index):
                result = self.run_task(index)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("positive integer", result.stderr)

    def test_out_of_range_task_fails(self):
        self.commands("echo test.json_1\n")
        self.assertNotEqual(self.run_task("2").returncode, 0)

    def test_valid_command_runs_and_creates_log(self):
        self.commands("echo test.json_1\n")
        result = self.run_task("1")
        self.assertEqual(result.returncode, 0, result.stderr)
        log = (self.root / "build/build_logs/test.json_1.log").read_text(
            encoding="utf-8"
        )
        self.assertIn("Build started", log)
        self.assertIn("exe_time:", log)

    def test_failed_command_still_fails(self):
        self.commands("false test.json_1\n")
        self.assertNotEqual(self.run_task("1").returncode, 0)


if __name__ == "__main__":
    unittest.main()
