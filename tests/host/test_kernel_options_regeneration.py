# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check that repeated generation reflects the current kernel option set."""

import configparser
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts/kernel/binary_script/gen_ops_compile_ini.py"
)


def generate(output, options):
    subprocess.run(
        [sys.executable, str(SCRIPT), str(output), "", "", "auto_sync", options],
        check=True,
        capture_output=True,
        text=True,
    )


class KernelOptionsRegenerationTest(unittest.TestCase):
    def test_removed_compute_unit_does_not_keep_old_options(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            unrelated = output / "unrelated.ini"
            unrelated.write_text("preserve me", encoding="utf-8")
            generate(output, "Example ascend910b -O2/Example ascend950 -O3")
            self.assertTrue((output / "kernel-options-ascend910b.ini").exists())
            generate(output, "Example ascend950 -O1")
            self.assertFalse((output / "kernel-options-ascend910b.ini").exists())
            config = configparser.ConfigParser()
            config.read(output / "kernel-options-ascend950.ini", encoding="utf-8")
            self.assertEqual(config["Example"]["options"], "-O1")
            self.assertEqual(unrelated.read_text(encoding="utf-8"), "preserve me")

    def test_removing_all_options_removes_old_generated_files(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            generate(output, "Example ascend910b -O2")
            generate(output, "options")
            self.assertEqual(list(output.glob("kernel-options-*.ini")), [])


if __name__ == "__main__":
    unittest.main()
