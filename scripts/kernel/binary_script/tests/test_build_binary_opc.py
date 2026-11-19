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
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "build_binary_opc.sh"
BASH = os.environ.get("BASH", "bash")


class TestBinaryTaskGeneratorStatus(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nn-opc-wrapper-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "wrapper.sh").write_bytes(SCRIPT.read_bytes())
        (self.root / "get_threadnum_with_op.sh").write_text("", encoding="utf-8")
        (self.root / "build_binary_opc_gen_task.sh").write_text(
            '#!/bin/bash\necho generator-output\nexit "$GENERATOR_RC"\n',
            encoding="utf-8",
        )

    def run_wrapper(self, generator_status):
        env = os.environ.copy()
        env["GENERATOR_RC"] = str(generator_status)
        env["TEST_PYTHON"] = sys.executable
        return subprocess.run(
            [
                BASH,
                "wrapper.sh",
                "Example",
                "ascend950",
                "build",
                "Release",
                "OFF",
                "OFF",
                "OFF",
                "bisheng_flags=",
                "kernel_template_input=",
            ],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
        )

    def test_generator_failure_is_returned(self):
        result = self.run_wrapper(37)
        self.assertEqual(result.returncode, 37, result.stdout + result.stderr)
        self.assertIn("generator-output", result.stdout)
        self.assertIn("ErrorCode[37]", result.stdout)

    def test_generator_success_is_unchanged(self):
        result = self.run_wrapper(0)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("generator-output", result.stdout)

    def test_missing_config_failure_reaches_wrapper(self):
        source = SCRIPT.parent
        (self.root / "gen_opc_json_with_impl_mode.py").write_bytes(
            (source / "gen_opc_json_with_impl_mode.py").read_bytes()
        )
        (self.root / "binary_util").mkdir()
        (self.root / "binary_util/util.py").write_bytes(
            (source / "binary_util/util.py").read_bytes()
        )
        (self.root / "build_binary_opc_gen_task.sh").write_text(
            '#!/bin/bash\n"$TEST_PYTHON" gen_opc_json_with_impl_mode.py missing.json out.json high_performance\n',
            encoding="utf-8",
        )
        result = self.run_wrapper(0)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ori_json doesnt exist", result.stdout)


if __name__ == "__main__":
    unittest.main()
