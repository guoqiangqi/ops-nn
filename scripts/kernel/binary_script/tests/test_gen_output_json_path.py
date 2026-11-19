#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).parents[1] / "gen_output_json.py"


class TestOutputJsonDirectory(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nn-output-json-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "input.json"
        self.input.write_text(
            json.dumps({"op_type": "Example", "op_list": []}), encoding="utf-8"
        )
        self.output = self.root / "output.json"

    def run_generator(self, kernel_output):
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                str(self.input),
                str(kernel_output),
                str(self.output),
            ],
            capture_output=True,
            text=True,
        )

    def test_missing_directory_fails_without_overwriting_output(self):
        self.output.write_text('{"stale": true}', encoding="utf-8")
        result = self.run_generator(self.root / "missing")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("kernel_output", result.stdout)
        self.assertEqual(
            json.loads(self.output.read_text(encoding="utf-8")), {"stale": True}
        )

    def test_regular_file_is_not_an_output_directory(self):
        path = self.root / "regular-file"
        path.write_text("not a directory", encoding="utf-8")
        self.assertNotEqual(self.run_generator(path).returncode, 0)
        self.assertFalse(self.output.exists())

    def test_existing_empty_directory_supports_empty_task_list(self):
        directory = self.root / "kernel"
        directory.mkdir()
        result = self.run_generator(directory)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            json.loads(self.output.read_text(encoding="utf-8")), {"binList": []}
        )

    def test_existing_directory_generates_metadata(self):
        directory = self.root / "kernel"
        directory.mkdir()
        self.input.write_text(
            json.dumps(
                {"op_type": "Example", "op_list": [{"bin_filename": "example"}]}
            ),
            encoding="utf-8",
        )
        (directory / "example.json").write_text(
            json.dumps({"supportInfo": {"inputs": [], "outputs": []}}), encoding="utf-8"
        )
        result = self.run_generator(str(directory) + os.sep)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        entries = json.loads(self.output.read_text(encoding="utf-8"))["binList"]
        self.assertEqual(len(entries), 1)
        self.assertTrue(entries[0]["binInfo"]["jsonFilePath"].endswith("example.json"))


if __name__ == "__main__":
    unittest.main()
