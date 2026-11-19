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


SCRIPT = Path(__file__).parents[1] / "build_binary_op_exe_task_out.sh"
BASH = os.environ.get("BASH", "bash")


class TestBinaryOutputTasks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nn-output-task-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "task.sh").write_bytes(SCRIPT.read_bytes())
        (self.root / "build_env.sh").write_text(
            "OPC_TASK_NAME=opc_cmd.sh\nOUT_TASK_NAME=out_cmd.sh\n", encoding="utf-8"
        )
        self.commands = self.root / "build/opc_cmd"
        self.commands.mkdir(parents=True)

    def run_task(self):
        return subprocess.run(
            [BASH, "task.sh", "build"], cwd=self.root, capture_output=True, text=True
        )

    def test_missing_output_tasks_fail_when_compile_tasks_exist(self):
        (self.commands / "opc_cmd.sh").write_text(
            "echo kernel.json_1\n", encoding="utf-8"
        )
        result = self.run_task()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("output task file is missing or empty", result.stderr)

    def test_empty_output_tasks_fail_when_compile_tasks_exist(self):
        (self.commands / "opc_cmd.sh").write_text(
            "echo kernel.json_1\n", encoding="utf-8"
        )
        (self.commands / "out_cmd.sh").write_text("", encoding="utf-8")
        self.assertNotEqual(self.run_task().returncode, 0)

    def test_no_compile_tasks_can_remain_a_noop(self):
        self.assertEqual(self.run_task().returncode, 0)
        (self.commands / "opc_cmd.sh").write_text("", encoding="utf-8")
        self.assertEqual(self.run_task().returncode, 0)

    def test_existing_output_task_runs(self):
        (self.commands / "opc_cmd.sh").write_text(
            "echo kernel.json_1\n", encoding="utf-8"
        )
        (self.commands / "out_cmd.sh").write_text(
            "echo output-task\n", encoding="utf-8"
        )
        result = self.run_task()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("output-task", result.stdout)

    def test_output_task_failure_remains_nonzero(self):
        (self.commands / "opc_cmd.sh").write_text(
            "echo kernel.json_1\n", encoding="utf-8"
        )
        (self.commands / "out_cmd.sh").write_text("false\n", encoding="utf-8")
        self.assertNotEqual(self.run_task().returncode, 0)


if __name__ == "__main__":
    unittest.main()
