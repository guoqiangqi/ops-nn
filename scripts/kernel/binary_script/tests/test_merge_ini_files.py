# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "merge_ini_files.py"


class TestMergeIniFiles(unittest.TestCase):
    def test_write_failure_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "input.ini"
            source.write_text("[kernel]\nmode=normal\n", encoding="utf-8")
            output = root / "missing" / "merged.ini"

            result = subprocess.run(
                [
                    sys.executable,
                    str(SOURCE),
                    str(source),
                    "--output-file",
                    str(output),
                ],
                text=True,
                capture_output=True,
                check=False,
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("[ERROR] merge ini files failed", result.stdout)

    def test_success_writes_merged_ini(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "input.ini"
            source.write_text("[kernel]\nmode=normal\n", encoding="utf-8")
            output = root / "merged.ini"

            result = subprocess.run(
                [
                    sys.executable,
                    str(SOURCE),
                    str(source),
                    "--output-file",
                    str(output),
                ],
                text=True,
                capture_output=True,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("[kernel]\nmode=normal", output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
