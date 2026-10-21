# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compare the actual port with the supplied ASC planner and device API call traces.

No SDK is used: memory bounds and event lifetimes are modeled, not instruction
semantics/timing. Set ITERBATCH_CASE_A_REFERENCE and CXX when necessary.
"""
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import tempfile
import unittest

TEST_DIR = Path(__file__).resolve().parent
REPO = TEST_DIR.parents[5]
REFERENCE = Path(os.environ.get("ITERBATCH_CASE_A_REFERENCE", str(REPO.parent / "remote_log/asc/iterbatch_unified_3510_fp16.asc")))

class CaseAPortTest(unittest.TestCase):
    def compile_and_run(self, source_text):
        compiler = os.environ.get("CXX") or shutil.which("g++")
        if not compiler:
            self.skipTest("A C++17 host compiler is required")
        with tempfile.TemporaryDirectory(prefix="case_a_port_") as d:
            root = Path(d)
            (root / "kernel_basic_intf.h").write_text("// Host shim already included.\n", encoding="utf-8")
            source = root / "check.cpp"
            source.write_text(source_text, encoding="utf-8")
            exe = root / ("check.exe" if os.name == "nt" else "check")
            result = subprocess.run([compiler, *shlex.split(os.environ.get("CASE_A_TEST_CXXFLAGS", "")), "-std=c++17", "-O2", "-I", str(root), "-I", str(REPO), "-I", str(TEST_DIR), str(source), "-o", str(exe)], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(result.returncode, 0, result.stdout)
            result = subprocess.run([str(exe)], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(result.returncode, 0, result.stdout)
            print(result.stdout.strip())

    def test_planner_and_guard_boundaries(self):
        # These checks must run even when the external reference is unavailable.
        self.compile_and_run((TEST_DIR / "iterbatch_case_a_boundaries.cpp").read_text(encoding="utf-8"))

    def test_reference_planner_and_kernel_traces(self):
        if not REFERENCE.is_file():
            self.skipTest("Set ITERBATCH_CASE_A_REFERENCE to the supplied ASC")
        text = REFERENCE.read_text(encoding="utf-8")
        start = text.index("template<bool TAIL=false>\nclass IterBatchAEvents3510")
        end = text.index('extern "C" __global__', start)
        original_class = text[start:end]
        preamble = '''#include "iterbatch_case_a_sdk_mock.h"
#define ITERBATCH_HOST_ONLY
#define main asc_reference_main
#include "''' + REFERENCE.as_posix() + '''"
#undef main
#include "matmul/batch_mat_mul_v3/op_host/op_tiling/arch35/batch_matmul_v3_iterbatch_case_a_plan.h"
#include "matmul/batch_mat_mul_v3/op_kernel/arch35/batch_mat_mul_v3_iterbatch_case_a.h"
using namespace AscendC;
'''
        main = r'''
using namespace optiling::batch_matmul_v3_advanced;
int main() {
 uint64_t checked=0;
 for(uint32_t m : {1,2,4,16,31,32,64,128,129,256,512})
 for(uint32_t k : {1,15,16,17,31,64,127,128,192,256,512})
 for(uint32_t n : {1,15,16,17,31,64,128,129,256,512,1024}) {
  ib::Options o;o.b=32;o.m=m;o.k=k;o.n=n;
  ib::Tiling t;
  if(!ib::MakeFull(o,ib::BR_A,t)) continue;
  IterBatchCaseATile tile;
  Check(SelectIterBatchCaseATile(m,n,k,TOTAL_L0A_SIZE,TOTAL_L0B_SIZE,TOTAL_L0C_SIZE,tile),"plan missing");
  Check(tile.baseM==t.baseM && tile.baseN==t.baseN && tile.baseK==t.baseK,"planner differs from ASC");
  t.m=m;t.k=k;t.n=n;t.hasTail=ib::HasTail(t);
  BatchMatMulV3IterBatchBasicTilingData u;
  u.m=m;u.n=n;u.k=k;u.b=32;u.baseM=tile.baseM;u.baseN=tile.baseN;u.baseK=tile.baseK;
  Check(BatchMatMulV3Advanced::CanRunIterBatchCaseA(u),"kernel guard rejected valid ASC plan");
  for(uint32_t b : {1,17,32}) for(uint32_t core : {0U,b-1,b}) {
   t.batch=b;t.blocks=b;u.b=b;
   Reset(b,m,k,n,core);
   if(t.hasTail) {IterBatchAEvents3510<true> a;a.Init((GM_ADDR)gmA,(GM_ADDR)gmB,(GM_ADDR)gmC,t);a.Process();}
   else {IterBatchAEvents3510<false> a;a.Init((GM_ADDR)gmA,(GM_ADDR)gmB,(GM_ADDR)gmC,t);a.Process();}
   Drained();const auto expected=trace;
   Reset(b,m,k,n,core);
   BatchMatMulV3Advanced::RunIterBatchCaseA<half>((GM_ADDR)gmA,(GM_ADDR)gmB,(GM_ADDR)gmC,u);
   Drained();Check(trace==expected,"FP16 device call trace differs from ASC");
   Reset(b,m,k,n,core);
   BatchMatMulV3Advanced::RunIterBatchCaseA<bfloat16_t>((GM_ADDR)gmA,(GM_ADDR)gmB,(GM_ADDR)gmC,u);
   Drained();
   for(auto& row:trace) if(row[0]==8) {Check(row[7]==unsigned(QuantMode_t::F322BF16),"BF16 output conversion");row[7]=unsigned(QuantMode_t::F322F16);}
   Check(trace==expected,"BF16 scheduling differs from FP16");
   ++checked;
  }
 }
 IterBatchCaseATile invalid;
 Check(!SelectIterBatchCaseATile(0,128,128,65536,65536,262144,invalid),"zero M accepted");
 Check(!SelectIterBatchCaseATile(16,128,128,1,1,1,invalid),"invalid capacity accepted");
 BatchMatMulV3IterBatchBasicTilingData u;u.m=16;u.n=128;u.k=128;u.b=33;
 Check(!BatchMatMulV3Advanced::CanRunIterBatchCaseA(u),"multi-batch guard");
 u.b=32;u.innerBatch=2;Check(!BatchMatMulV3Advanced::CanRunIterBatchCaseA(u),"view guard");
 u.innerBatch=0;u.baseK=0;Check(!BatchMatMulV3Advanced::CanRunIterBatchCaseA(u),"zero tile guard");
 std::cout<<"PASS: "<<checked<<" ASC/port trace comparisons, FP16/BF16, tails and split MN; buffers/events checked.\n";
}
'''
        self.compile_and_run(preamble + original_class + main)

if __name__ == "__main__":
    unittest.main()
