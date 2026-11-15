#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class Cast32TilingContractTest(unittest.TestCase):
    def test_3510_basic_mm_device_selections(self):
        source = (ROOT / "op_kernel/arch35/fused_mat_mul_tilingkey.h").read_text(
            encoding="utf-8"
        )
        # Restrict the check to the 3510 and 16cast32 guarded section, not the
        # separate 920x selections or an unrelated operation's template.
        section = source.split("#if defined(FUSED_MATMUL_SELECT_16CAST32)", 1)[1].split(
            "#endif", 1
        )[0]
        entries = section.split("ASCENDC_TPL_ARGS_SEL(")[1:]
        basic = [entry for entry in entries if re.search(r"\bMAT_MUL_BASIC\b", entry)]
        selections = {}
        for entry in basic:
            fields = dict(
                re.findall(
                    r"ASCENDC_TPL_UINT_SEL\((\w+),\s*ASCENDC_TPL_UI_LIST,\s*([^)]*)\)",
                    entry,
                )
            )
            output = fields["L0C2OUT_MODEL"].strip()
            selections[output] = (
                entry,
                {item.strip() for item in fields["FULL_LOAD"].split(",")},
            )
            self.assertEqual(fields["API_LEVEL"].strip(), "MAT_MUL_BASIC_LEVEL")
            self.assertEqual(fields["BATCH_ITER_MODEL"].strip(), "MAT_MUL_FOR_BATCH")
            self.assertEqual(fields["OPTYPE"].strip(), "F_OPTYPE_16CAST32")
            self.assertEqual(
                fields["INNER_PRECISE"].strip(), "F_INNER_PRECISE_HIGH_PERFORMANCE"
            )
            self.assertEqual(
                set(
                    fields["TRANS_MODEL"].replace(" ", "").replace("\n", "").split(",")
                ),
                {"F_NO_TRANS", "F_A_TRANS", "F_B_TRANS", "F_AB_TRANS"},
            )
            self.assertIn("MatMulV3BasicTilingData", entry)

        otf, otf_loads = selections["MAT_MUL_ON_THE_FLY"]
        fixpipe, fixpipe_loads = selections["MAT_MUL_1V2_ND_ALIG_FIXPIPE"]
        self.assertIn("ASCENDC_TPL_AIC_ONLY", otf)
        self.assertIn("ASCENDC_TPL_MIX_AIC_1_2", fixpipe)
        self.assertEqual(
            otf_loads,
            {"MAT_MUL_NO_FULL_LOAD", "MAT_MUL_A_FULL_LOAD", "MAT_MUL_B_FULL_LOAD"},
        )
        self.assertEqual(fixpipe_loads, {"MAT_MUL_NO_FULL_LOAD", "MAT_MUL_B_FULL_LOAD"})

    def test_host_and_kernel_path_for_16cast32(self):
        workspace = ROOT.parents[1]
        helper = (
            workspace
            / "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_helper.cpp"
        ).read_text(encoding="utf-8")
        fixpipe = helper.split("MatMulV3L0C2Out GetL0C2OutDav3510(", 1)[1].split(
            "// 全 dtype", 1
        )[0]
        self.assertIn("args.cType == ge::DT_FLOAT", fixpipe)
        self.assertIn("runInfo.splitM = true", fixpipe)
        self.assertIn("MatMulV3L0C2Out::ND_FIXPIPE_1_2", fixpipe)
        kernel = (ROOT / "op_kernel/fused_mat_mul.cpp").read_text(encoding="utf-8")
        self.assertIn("OPTYPE == F_OPTYPE_NONE || OPTYPE == F_OPTYPE_16CAST32", kernel)
        basic = kernel.split("void FusedMatMulBasicMm(", 1)[1].split(
            "void FusedMatMulBasicBmm(", 1
        )[0]
        self.assertIn("MatMulFixpipeOptiActKernel<", basic)
        self.assertIn(
            "FULL_LOAD == MAT_MUL_NO_FULL_LOAD || FULL_LOAD == MAT_MUL_B_FULL_LOAD",
            basic,
        )


if __name__ == "__main__":
    unittest.main()
