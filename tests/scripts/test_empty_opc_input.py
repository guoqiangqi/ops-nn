# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ADAPTER = Path(__file__).resolve().parents[2] / "scripts/util/kernel_spec_adapter.py"


class TestEmptyOpcInput(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)
        self.input = self.work / "request.json"
        self.result = (
            self.work / "results/ascend950/StatelessBernoulli/high_performance_80.json"
        )
        self.directory = (
            self.work / "input/ascend950/StatelessBernoulli/high_performance_80"
        )

    def run_adapter(self, mode="SK", child="pass"):
        return subprocess.run(
            [
                sys.executable,
                str(ADAPTER),
                "run",
                str(self.result),
                str(self.directory),
                sys.executable,
                "-c",
                child,
                f"--input_param={self.input}",
                f"--kernel-spec={mode}",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_empty_input_skips_child_and_finish_accepts_filtered(self):
        self.input.write_text(
            json.dumps({"op_type": "StatelessBernoulli", "op_list": []})
        )
        for mode in ("Normal", "SK"):
            with self.subTest(mode=mode):
                self.directory.mkdir(parents=True, exist_ok=True)
                (self.directory / "stale_manifest.json").write_text("{}")
                install = self.work / "install.cmake"
                install.write_text("stale install")
                result = self.run_adapter(mode, "raise SystemExit(17)")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    json.loads(self.result.read_text()),
                    {
                        "status": "filtered",
                        "source": "",
                        "reason": "empty OPC input",
                    },
                )
                self.assertIn("Skip empty OPC input", result.stdout)
                self.assertFalse(self.directory.exists())
                self.assertFalse(install.exists())
                config = self.work / "config.json"
                config.write_text(
                    json.dumps(
                        {"mode": mode, "tasks": [["StatelessBernoulli", "ascend950"]]}
                    )
                )
                finish = subprocess.run(
                    [
                        sys.executable,
                        str(ADAPTER),
                        "finish",
                        str(config),
                        str(self.work),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(finish.returncode, 0, finish.stderr)
                receipt = self.directory.parent / ".producer-result.json"
                self.assertEqual(json.loads(receipt.read_text())["status"], "filtered")

    def test_nonempty_success_still_requires_resource(self):
        self.input.write_text(json.dumps({"op_list": [{"bin_filename": "kernel"}]}))
        for mode in ("Normal", "SK"):
            with self.subTest(mode=mode):
                result = self.run_adapter(mode)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(
                    "Kernel compilation produced no Kernel Spec result", result.stderr
                )
                self.assertEqual(
                    json.loads(self.result.read_text())["status"], "failed"
                )

    def test_nonempty_child_failure_is_preserved(self):
        self.input.write_text(json.dumps({"op_list": [{"bin_filename": "kernel"}]}))
        result = self.run_adapter(child="raise SystemExit(17)")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Kernel compilation failed (17)", result.stderr)
        self.assertEqual(json.loads(self.result.read_text())["status"], "failed")

    def test_invalid_input_is_not_filtered(self):
        for payload in ("", "{", "{}"):
            with self.subTest(payload=payload):
                self.input.write_text(payload)
                result = self.run_adapter()
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(
                    json.loads(self.result.read_text())["status"], "failed"
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
