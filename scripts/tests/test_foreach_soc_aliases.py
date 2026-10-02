#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import importlib.util
from pathlib import Path
import unittest

SOURCE = Path(__file__).parents[2] / "scripts/ci/gen_ops_soc.py"
SPEC = importlib.util.spec_from_file_location("gen_ops_soc", SOURCE)
SOC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SOC)


class ForeachSocAliasesTest(unittest.TestCase):
    def test_specific_alias_does_not_add_generic_platforms(self):
        for alias, expected in (
            ("910B_93", ["ascend910_93"]),
            ("910B_95", ["ascend950"]),
            ("910_93", ["ascend910_93"]),
            ("910_55", ["ascend910_55"]),
            ("910B", ["ascend910b"]),
            ("910", ["ascend910"]),
        ):
            with self.subTest(alias=alias):
                self.assertEqual(SOC.parse_foreach_config(alias), expected)

    def test_combined_and_case_insensitive_aliases_still_work(self):
        self.assertEqual(
            set(SOC.parse_foreach_config("A2_A5")), {"ascend910b", "ascend950"}
        )
        self.assertEqual(SOC.parse_foreach_config("910b_95"), ["ascend950"])
        self.assertEqual(SOC.parse_foreach_config("NO_SUPPORTED_PLATFORM"), [])

    def test_foreach_macro_extraction_uses_specific_platform(self):
        self.assertEqual(
            SOC.extract_foreach_opdef_configs("FOREACH_OPDEF_END_910B_95(Add);"),
            ["ascend950"],
        )

    def test_real_foreach_macro_suffixes(self):
        for suffix, expected in (
            ("910B_ONLY", {"ascend910b"}),
            ("910A_AND_910B", {"ascend910", "ascend910b"}),
            ("910_93_ONLY", {"ascend910_93"}),
            (
                "910A_AND_910B_AND_910_93",
                {"ascend910", "ascend910b", "ascend910_93"},
            ),
            ("Atlas_A2_AND_910_93", {"ascend910b", "ascend910_93"}),
            (
                "Atlas_A2_AND_910_93_AND_A5",
                {"ascend910b", "ascend910_93", "ascend950"},
            ),
        ):
            with self.subTest(suffix=suffix):
                self.assertEqual(set(SOC.parse_foreach_config(suffix)), expected)
                self.assertEqual(
                    set(
                        SOC.extract_foreach_opdef_configs(
                            f"FOREACH_OPDEF_END_{suffix}(Demo);"
                        )
                    ),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
