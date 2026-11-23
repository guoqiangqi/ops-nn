# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[2]
CASES = [
    ("hard_sigmoid", "float32", "golden.bin", "output.bin", [], struct.pack("f", 1)),
    (
        "softplus_v2_grad",
        "float32",
        "case_golden.bin",
        "case_npuout.bin",
        ["case", "float32"],
        struct.pack("f", 1),
    ),
    (
        "softplus_v2_grad",
        "float16",
        "case_golden.bin",
        "case_npuout.bin",
        ["case", "float16"],
        struct.pack("H", 0x3C00),
    ),
    (
        "softplus_v2_grad",
        "bfloat16",
        "case_golden.bin",
        "case_npuout.bin",
        ["case", "bfloat16"],
        struct.pack("H", 0x3F80),
    ),
]


class CompareFileIntegrityTest(unittest.TestCase):
    def test_file_integrity_and_numeric_results(self):
        for op, dtype, golden_name, output_name, args, one in CASES:
            scenarios = [
                ("equal", one * 2, one * 2, True),
                ("empty", b"", b"", False),
                ("short", b"x", b"x", False),
                ("partial_tail", one + b"x", one + b"y", False),
                ("different_counts", one * 2, one, False),
                ("numeric_mismatch", one, bytes(len(one)), False),
                ("missing", one, None, False),
            ]
            for name, golden, output, expected in scenarios:
                with self.subTest(op=op, dtype=dtype, scenario=name):
                    with tempfile.TemporaryDirectory() as tmp:
                        folder = pathlib.Path(tmp)
                        source = (
                            ROOT
                            / "activation"
                            / op
                            / "tests/ut/op_kernel"
                            / (op + "_data")
                            / "compare_data.py"
                        )
                        script = folder / "compare_data.py"
                        shutil.copyfile(source, script)
                        (folder / golden_name).write_bytes(golden)
                        if output is not None:
                            (folder / output_name).write_bytes(output)
                        result = subprocess.run(
                            [sys.executable, str(script), *args],
                            cwd=folder,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                        )
                        self.assertEqual(result.returncode == 0, expected, result.stdout)


if __name__ == "__main__":
    unittest.main()
