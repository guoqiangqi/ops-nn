# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""SDK-free Case C planner checks; reference comparisons are optional."""
import os
import ast
import itertools
import csv
import re
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

TEST_DIR = Path(__file__).resolve().parent
REPO = TEST_DIR.parents[5]
REFERENCE = Path(os.environ.get(
    "ITERBATCH_CASE_C_REFERENCE", str(REPO.parent / "remote_log/asc/iterbatch_unified_3510_fp16.asc")))


class CaseCPlannerTest(unittest.TestCase):
    def compile_and_run(self, preamble="", test_file="iterbatch_case_c_plan_test.cpp"):
        compiler = os.environ.get("CXX") or shutil.which("g++")
        if not compiler:
            self.skipTest("A C++17 compiler is required; set CXX")
        with tempfile.TemporaryDirectory(prefix="case_c_plan_") as tmp:
            root = Path(tmp)
            (root / "kernel_basic_intf.h").write_text("// Host model included.\n", encoding="utf-8")
            source = root / "check.cpp"
            shared = (REPO / "matmul/mat_mul_v3/op_kernel/arch35/mat_mul_tiling_data.h").read_text(encoding="utf-8")
            old_struct = re.search(r"struct BatchMatMulV3IterBatchBasicTilingData \{.*?\n\};", shared, re.S).group()
            wire_preamble = '#include <cstdint>\nenum class L2CacheMode : uint32_t { L2_CACHE_DEFAULT = 0 };\n' + old_struct + '\n'
            wire_preamble += '#include "matmul/batch_mat_mul_v3/op_kernel/arch35/batch_mat_mul_v3_iterbatch_tiling_data.h"\n'
            source.write_text(wire_preamble + preamble + ((TEST_DIR / test_file).read_text(encoding="utf-8") if test_file else ""),
                              encoding="utf-8")
            exe = root / ("check.exe" if os.name == "nt" else "check")
            command = [compiler, *shlex.split(os.environ.get("CASE_C_TEST_CXXFLAGS", "")),
                       "-std=c++17", "-O2", "-I", str(REPO), "-I", str(root), "-I", str(TEST_DIR), str(source), "-o", str(exe)]
            built = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            self.assertEqual(built.returncode, 0, built.stdout)
            run = subprocess.run([str(exe)], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            self.assertEqual(run.returncode, 0, run.stdout)
            print(run.stdout.strip())

    def test_boundaries(self):
        self.compile_and_run()

    def test_reference_planner(self):
        if not REFERENCE.is_file():
            self.skipTest("Set ITERBATCH_CASE_C_REFERENCE to the supplied ASC")
        self.compile_and_run(
            '#define ITERBATCH_HOST_ONLY\n#define main asc_reference_main\n'
            f'#include "{REFERENCE.as_posix()}"\n#undef main\n#define CASE_C_REFERENCE\n')

    def test_kernel_model(self):
        self.compile_and_run('#include "iterbatch_case_c_sdk_mock.h"\n#include <iostream>\nusing namespace AscendC;\n',
                             "iterbatch_case_c_kernel_test.cpp")

    def test_reference_kernel(self):
        if not REFERENCE.is_file():
            self.skipTest("Set ITERBATCH_CASE_C_REFERENCE to the supplied ASC")
        reference = REFERENCE.read_text(encoding="utf-8")
        start = reference.index("template <uint32_t MODE, bool TAIL=false>")
        end = reference.index("// B owns its L1/L0 buffers", start)
        self.compile_and_run(
            '#include "iterbatch_case_c_sdk_mock.h"\n'
            '#define ITERBATCH_HOST_ONLY\n#define main asc_reference_main\n'
            f'#include "{REFERENCE.as_posix()}"\n#undef main\n'
            '#define CASE_C_REFERENCE\nusing namespace AscendC;\n' + reference[start:end],
            "iterbatch_case_c_kernel_test.cpp")

    def test_host_methods(self):
        host = REPO / "matmul/batch_mat_mul_v3/op_host/op_tiling/arch35"
        header = (host / "batch_matmul_v3_iterbatch_basicapi_tiling.h").read_text(encoding="utf-8")
        source = (host / "batch_matmul_v3_iterbatch_basicapi_tiling.cpp").read_text(encoding="utf-8")
        # Compile real class/method bodies; substitute only unavailable framework headers.
        header = re.sub(r"^#include.*$", "", header, flags=re.MULTILINE)
        source = re.sub(r"^#include.*$", "", source, flags=re.MULTILINE)
        # Windows uses LLP64, while production targets LP64. Keep literal types consistent in this harness.
        source = re.sub(r"(\d+)UL\b", r"uint64_t(\1)", source)
        key = (REPO / "matmul/batch_mat_mul_v3/op_kernel/arch35/batch_mat_mul_v3_tiling_key.h").read_text(encoding="utf-8")
        constants = "\n".join(re.findall(r"^#define MAT_MUL_.*$", key, flags=re.MULTILINE))
        preamble = '#include "iterbatch_case_c_host_mock.h"\n' + constants + '\n'
        preamble += '#include "matmul/batch_mat_mul_v3/op_host/op_tiling/arch35/batch_matmul_v3_iterbatch_case_c_plan.h"\n'
        self.compile_and_run(preamble + header + source, "iterbatch_case_c_host_test.cpp")

    def test_route_registration(self):
        base = REPO / "matmul/batch_mat_mul_v3"
        strategy = (base / "op_host/op_tiling/arch35/batch_matmul_v3_tiling_strategy.h").read_text(encoding="utf-8")
        dav3510 = strategy.split("{NpuArch::DAV_3510,", 1)[1].split("{NpuArch::DAV_RESV,", 1)[0]
        priorities = re.findall(r"strategy::(\w+)", dav3510)
        self.assertNotIn("ITER_BATCH_CASE_C", priorities)
        self.assertLess(priorities.index("ITER_BATCH_BASICAPI"), priorities.index("ITER_BATCH"))
        self.assertNotIn("ITER_BATCH_CASE_C", strategy.split("{NpuArch::DAV_RESV,", 1)[1])
        key = (base / "op_kernel/arch35/batch_mat_mul_v3_tiling_key.h").read_text(encoding="utf-8")
        self.assertIn("ASCENDC_TPL_TILING_STRUCT_SEL(BatchMatMulV3IterBatchTilingData)", key)
        kernel = (base / "op_kernel/arch35/batch_mat_mul_v3.cpp").read_text(encoding="utf-8")
        self.assertNotIn("MAT_MUL_ITER_BATCH_CASE_C", key + kernel)
        self.assertIn("DecodeIterBatchCaseC(extended, GetBlockNum())", kernel)
        self.assertIn("RunIterBatchCaseC<DTYPE_X1>", kernel)
        # Expand the registered IterBatch ON_THE_FLY combinations: exact coverage, no duplicate keys.
        constants = {name: int(value) for name, value in re.findall(r"^#define (MAT_MUL_\w+) (\d+)", key, re.M)}
        entries = {}
        for block in key.split("#else\n    /* NN Tensor", 1)[1].split("ASCENDC_TPL_ARGS_SEL(")[1:]:
            fields = re.findall(r"ASCENDC_TPL_UINT_SEL\((\w+),\s*ASCENDC_TPL_UI_LIST,\s*([^)]*)\)", block)
            values = {name: [constants[v.strip()] for v in vals.split(",")] for name, vals in fields}
            if (values.get("BATCH_ITER_MODEL") != [1] or values.get("BATCH_L0C2OUT_MODEL") != [0]
                    or values.get("BATCH_API_LEVEL") == [0]):
                continue
            struct = re.search(r"ASCENDC_TPL_TILING_STRUCT_SEL\((\w+)\)", block).group(1)
            for api, at, bt in itertools.product(values["BATCH_API_LEVEL"], values["BATCH_A_TRANS"], values["BATCH_B_TRANS"]):
                combination = (api, at, bt)
                self.assertNotIn(combination, entries)
                entries[combination] = struct
        self.assertEqual(set(entries), set(itertools.product((1, 2), (0, 1), (0, 1))))
        for combination, struct in entries.items():
            self.assertEqual(struct, "BatchMatMulV3IterBatchTilingData" if combination == (2, 0, 0)
                             else "BatchMatMulV3IterBatchBasicTilingData")


    def test_csv_matrix(self):
        folder = REPO / "matmul/batch_mat_mul_v3/tests/st/arch35"
        with (folder / "ttk_kernel_batch_mat_mul_v3_iterbatch_case_c_st.csv").open(newline="", encoding="utf-8") as f:
            kernel = list(csv.DictReader(f))
        with (folder / "ttk_aclnn_batch_mat_mul_v3_iterbatch_case_c_st.csv").open(newline="", encoding="utf-8") as f:
            api = list(csv.DictReader(f))
        self.assertEqual(len(kernel), 52)
        self.assertEqual(len(api), 34)
        self.assertEqual(len({r["testcase_name"] for r in kernel}), len(kernel))
        positives = [r for r in kernel if r["remark"].startswith("case_c;")]
        self.assertEqual(len(positives), 34)
        self.assertEqual(sum(ast.literal_eval(r["input_dtypes"])[0] == "bfloat16" for r in kernel), 26)
        for row in kernel:
            a, b, bias, _ = ast.literal_eval(row["input_shapes"])
            attrs = ast.literal_eval(row["attributes"])
            m, ka = (a[2], a[1]) if attrs.get("adj_x1") else a[1:]
            kb, n = (b[2], b[1]) if attrs.get("adj_x2") else b[1:]
            self.assertEqual(ka, kb)
            self.assertEqual(ast.literal_eval(row["output_shapes"]), ((max(a[0], b[0]), m, n),))
            dtype = ast.literal_eval(row["input_dtypes"])[0]
            self.assertEqual(ast.literal_eval(row["precision_tolerances"]),
                             ((0.008 if dtype == "bfloat16" else 0.001, 0.0),))
        shapes = []
        for row, api_row in zip(positives, api):
            a, b, _, _ = ast.literal_eval(row["input_shapes"])
            out, = ast.literal_eval(row["output_shapes"])
            self.assertEqual(ast.literal_eval(api_row["tensor_view_shapes"]), (a, b, out))
            dtype = ast.literal_eval(row["input_dtypes"])[0]
            self.assertEqual(ast.literal_eval(api_row["tensor_dtypes"]), (dtype, dtype, dtype))
            self.assertEqual(api_row["precision_tolerances"], row["precision_tolerances"])
            shapes.append((a[0], a[1], a[2], b[2]))
        body = '#include <iostream>\n#include "matmul/batch_mat_mul_v3/op_host/op_tiling/arch35/batch_matmul_v3_iterbatch_case_c_plan.h"\n'
        body += 'using namespace optiling::batch_matmul_v3_advanced;\nint main(){ unsigned seen=0;\n'
        for b, m, k, n in sorted(set(shapes)):
            body += f'{{IterBatchCaseCPlan t; if(!SelectIterBatchCaseCPlan({b},{m},{k},{n},{{524288,65536,65536,262144,32}},t))return 1; seen |= 1U << unsigned(t.mode);}}\n'
        body += 'if(seen!=30)return 2; std::cout << "PASS: CSV shape/dtype parity and all four admitted Case C modes.\\n";}\n'
        self.compile_and_run(body, None)


if __name__ == "__main__":
    unittest.main()
