#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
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


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ascendc_gen_options
import opdesc_parser


class ShortSocOptionsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="nn-short-soc-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.options_file = self.root / "custom_compile_options.ini"

    def read_options(self, compute_unit, op_type="Example"):
        ascendc_gen_options.gen_compile_options(
            str(self.options_file), op_type, compute_unit, ["-g"]
        )
        desc = opdesc_parser.OpDesc("Example")
        opdesc_parser._get_op_custom_options([desc], str(self.root))
        return desc

    def test_current_short_soc_names_survive_parsing(self):
        names = (
            "ascend031",
            "ascend035",
            "ascend310b",
            "ascend310p",
            "ascend910_93",
            "ascend950",
            "ascend350",
            "ascend910",
            "ascend5162",
            "ascend960dt",
            "ascend960pr",
        )
        for name in names:
            with self.subTest(soc=name):
                self.options_file.unlink(missing_ok=True)
                desc = self.read_options(name)
                self.assertEqual(desc.custom_compile_options[name], ["-g"])

    def test_multiple_short_names_keep_separate_options(self):
        desc = self.read_options("ascend950;ascend350")
        self.assertEqual(desc.custom_compile_options["ascend950"], ["-g"])
        self.assertEqual(desc.custom_compile_options["ascend350"], ["-g"])

    def test_generator_cli_output_is_accepted(self):
        generator = Path(ascendc_gen_options.__file__)
        result = subprocess.run(
            [
                sys.executable,
                str(generator),
                str(self.options_file),
                "Example",
                "ascend950",
                "-g",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        desc = opdesc_parser.OpDesc("Example")
        opdesc_parser._get_op_custom_options([desc], str(self.root))
        self.assertEqual(desc.custom_compile_options["ascend950"], ["-g"])

    def test_all_ops_option_keeps_short_name(self):
        desc = self.read_options("ascend950", op_type="ALL")
        self.assertEqual(desc.custom_all_compile_options["ascend950"], ["-g"])

    def test_existing_full_soc_aliases_keep_their_mapping(self):
        for long_name, short_name in (
            ("Ascend910B1", "ascend910b"),
            ("Ascend910_9391", "ascend910_93"),
            ("Ascend310P3", "ascend310p"),
        ):
            with self.subTest(soc=long_name):
                self.assertEqual(
                    opdesc_parser._trans_soc_ver_to_short(long_name), short_name
                )


if __name__ == "__main__":
    unittest.main()
