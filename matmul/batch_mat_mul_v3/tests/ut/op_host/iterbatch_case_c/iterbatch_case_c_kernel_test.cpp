// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "matmul/batch_mat_mul_v3/op_host/op_tiling/arch35/batch_matmul_v3_iterbatch_case_c_plan.h"
#include "matmul/batch_mat_mul_v3/op_kernel/arch35/batch_mat_mul_v3_iterbatch_case_c.h"
using namespace optiling::batch_matmul_v3_advanced;

#ifdef CASE_C_REFERENCE
template <bool TAIL>
void Reference(const ib::Tiling& t)
{
    switch (t.mode) {
#define RUN_MODE(mode)                                        \
    case ib::mode: {                                          \
        IterBatchStream3510<ib::mode, TAIL> op;               \
        op.Init((GM_ADDR)gmA, (GM_ADDR)gmB, (GM_ADDR)gmC, t); \
        op.Process();                                         \
        break;                                                \
    }
        RUN_MODE(A_K) RUN_MODE(B_K) RUN_MODE(A_PANEL) RUN_MODE(B_PANEL)
#undef RUN_MODE
    }
}
#endif
int main()
{
    const IterBatchCaseCCapacity caps{524288, 65536, 65536, 262144, 32};
    bool numericSeen[5][2]{};
    bool modeTailSeen[5][2]{};
    uint32_t checked = 0;
    // Cover each mode with and without tails, plus the supplied C examples.
    std::vector<std::array<uint32_t, 4>> shapes{{128, 512, 512, 128}, {128, 128, 512, 512}, {32, 512, 512, 128},
                                                {58, 512, 512, 128},  {33, 128, 512, 512},  {7, 512, 512, 128},
                                                {128, 511, 511, 127}, {128, 127, 511, 511}};
    for (uint32_t m : {64U, 128U, 256U, 512U})
        for (uint32_t k : {128U, 256U, 512U})
            for (uint32_t n : {64U, 128U, 256U, 512U}) {
                for (bool tail : {false, true}) {
                    IterBatchCaseCPlan t;
                    if (SelectIterBatchCaseCPlan(33, m - tail, k - tail, n - tail, caps, t) &&
                        !modeTailSeen[uint32_t(t.mode)][tail]) {
                        shapes.push_back({33, m - tail, k - tail, n - tail});
                        modeTailSeen[uint32_t(t.mode)][tail] = true;
                    }
                }
            }
    for (uint32_t mode = 1; mode <= 4; ++mode)
        Check(modeTailSeen[mode][0] && modeTailSeen[mode][1], "mode/tail coverage");
    for (const auto& shape : shapes) {
        auto [batch, m, k, n] = shape;
        IterBatchCaseCPlan plan;
        Check(SelectIterBatchCaseCPlan(batch, m, k, n, caps, plan), "plan missing");
        const auto& expected = plan;
        BatchMatMulV3IterBatchTilingData wire{};
        wire.basic.b = plan.batch;
        wire.basic.m = plan.m;
        wire.basic.n = plan.n;
        wire.basic.k = plan.k;
        wire.basic.baseM = plan.baseM;
        wire.basic.baseN = plan.baseN;
        wire.basic.baseK = plan.baseK;
        wire.mode = uint32_t(plan.mode);
        wire.kL1 = plan.kL1;
        wire.streamPanel = case_c_detail::IsAResident(plan) ? plan.panelN : plan.panelM;
        wire.residentPrefetch = plan.residentPrefetch;
        auto t = BatchMatMulV3Advanced::DecodeIterBatchCaseC(wire, plan.blocks);
        Check(t.aRows == expected.aRows && t.aCols == expected.aCols && t.bRows == expected.bRows &&
                  t.bCols == expected.bCols && t.aSlots == expected.aSlots && t.bSlots == expected.bSlots &&
                  t.hasTail == expected.hasTail && t.panelM == expected.panelM && t.panelN == expected.panelN,
              "compact wire decoding differs from Host plan");
#ifdef CASE_C_REFERENCE
        ib::Options opts;
        opts.b = batch;
        opts.m = m;
        opts.k = k;
        opts.n = n;
        ib::Tiling ref;
        Check(ib::MakeResident(opts, true, ref), "reference plan missing");
        ref.m = m;
        ref.k = k;
        ref.n = n;
        ref.hasTail = ib::HasTail(ref);
#endif
        for (uint32_t core : {0U, t.blocks / 2, t.blocks - 1, t.blocks}) {
#ifdef CASE_C_REFERENCE
            Reset(batch, m, k, n, core, t.blocks, false);
            if (ref.hasTail)
                Reference<true>(ref);
            else
                Reference<false>(ref);
            Drained();
            const auto expected = trace;
#endif
            // Integer arithmetic validates NZ offsets/accumulation independently
            // of the reference call trace. Quantization itself is not emulated.
            bool numbers = core == 0 && !numericSeen[t.mode][t.hasTail];
            Reset(batch, m, k, n, core, t.blocks, numbers);
            BatchMatMulV3Advanced::RunIterBatchCaseC<half>((GM_ADDR)gmA, (GM_ADDR)gmB, (GM_ADDR)gmC, t);
            Drained();
#ifdef CASE_C_REFERENCE
            Check(trace == expected, "FP16 call trace differs from ASC");
#else
            const auto expected = trace;
#endif
            numericSeen[t.mode][t.hasTail] = numericSeen[t.mode][t.hasTail] || numbers;
            Reset(batch, m, k, n, core, t.blocks, false);
            BatchMatMulV3Advanced::RunIterBatchCaseC<bfloat16_t>((GM_ADDR)gmA, (GM_ADDR)gmB, (GM_ADDR)gmC, t);
            Drained();
            for (auto& row : trace)
                if (row[0] == 12) {
                    Check(row[7] == unsigned(QuantMode_t::F322BF16), "BF16 conversion");
                    row[7] = unsigned(QuantMode_t::F322F16);
                }
            Check(trace == expected, "BF16 schedule differs from ASC");
            ++checked;
        }
    }
    for (uint32_t mode = 1; mode <= 4; ++mode)
        Check(numericSeen[mode][0] && numericSeen[mode][1], "missing numerical mode/tail coverage");
    std::cout << "PASS: " << checked
              << " kernel model cases, FP16/BF16; all modes/tails, slot bounds, queue lifetimes, "
                 "output coverage, inactive cores and independent integer arithmetic.\n";
}
