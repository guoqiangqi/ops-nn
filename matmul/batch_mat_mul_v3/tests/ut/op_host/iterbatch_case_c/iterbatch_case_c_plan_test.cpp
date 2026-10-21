// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include <iostream>
#include <stdexcept>
#include "matmul/batch_mat_mul_v3/op_host/op_tiling/arch35/batch_matmul_v3_iterbatch_case_c_plan.h"
using namespace optiling::batch_matmul_v3_advanced;

void Check(bool ok, const char* message)
{
    if (!ok) {
        throw std::runtime_error(message);
    }
}
const IterBatchCaseCCapacity DEFAULT_CAPS{524288, 65536, 65536, 262144, 32};

void CheckPlan(const IterBatchCaseCPlan& t, const IterBatchCaseCCapacity& caps)
{
    const bool ar = case_c_detail::IsAResident(t);
    const uint64_t a = 2ULL * t.aRows * t.aCols, b = 2ULL * t.bRows * t.bCols;
    Check(a * t.aSlots + b * t.bSlots <= caps.l1Bytes, "physical L1 overflow");
    Check(4ULL * t.baseM * t.baseK <= caps.l0ABytes, "L0A overflow");
    Check(4ULL * t.baseN * t.baseK <= caps.l0BBytes, "L0B overflow");
    Check(8ULL * t.baseM * t.baseN <= caps.l0CBytes, "L0C double buffer overflow");
    const uint32_t slots = t.batch > t.blocks ? 2 : 1;
    Check((ar ? a : b) + 2 * (ar ? b : a) <= caps.l1Bytes / slots, "paper budget exceeded");
    Check(t.residentPrefetch == (slots == 2), "resident prefetch missing");
    Check(t.baseM <= 4080 && t.baseN <= 4080 && t.baseK <= 4080, "instruction step overflow");
    Check(t.baseM % 16 == 0 && t.baseN % 16 == 0 && t.baseK % 16 == 0, "tile alignment");
    Check(t.panelM % t.baseM == 0 && t.panelN % t.baseN == 0 && t.kL1 % t.baseK == 0, "nested tile divisibility");
    // Count actual compact-GM reads: each input element must be imported once.
    uint64_t copied = 2ULL * t.k * (ar ? t.m : t.n);
    const uint32_t span = ar ? t.n : t.m, step = ar ? t.panelN : t.panelM;
    for (uint32_t p = 0; p < span; p += step) {
        for (uint32_t k = 0; k < t.k; k += t.kL1) {
            copied += 2ULL * std::min(step, span - p) * std::min(t.kL1, t.k - k);
        }
    }
    Check(copied == 2ULL * t.k * (uint64_t(t.m) + t.n), "input coverage or reload mismatch");
    // Contiguous intervals cover batches exactly, with a load imbalance <= 1.
    uint64_t end = 0;
    uint32_t minCount = UINT32_MAX, maxCount = 0;
    for (uint32_t core = 0; core < t.blocks; ++core) {
        const uint64_t first = uint64_t(t.batch) * core / t.blocks;
        const uint64_t next = uint64_t(t.batch) * (uint64_t(core) + 1) / t.blocks;
        Check(first == end && first < next, "batch partition gap/overlap/empty core");
        const auto count = static_cast<uint32_t>(next - first);
        minCount = std::min(minCount, count);
        maxCount = std::max(maxCount, count);
        end = next;
    }
    Check(end == t.batch && maxCount - minCount <= 1, "batch coverage/balance");
}

void Boundaries()
{
    IterBatchCaseCPlan t;
    for (uint64_t bad : std::initializer_list<uint64_t>{0, 65521, (1ULL << 32) + 128, UINT64_MAX}) {
        for (int axis = 0; axis < 3; ++axis) {
            uint64_t dims[] = {128, 512, 512};
            dims[axis] = bad;
            t.baseK = 16;
            Check(!SelectIterBatchCaseCPlan(128, dims[0], dims[1], dims[2], DEFAULT_CAPS, t), "bad dimension");
            Check(t.baseK == 0 && t.batch == 0, "failure left stale plan");
        }
    }
    for (uint64_t b : {0ULL, 1ULL << 32}) {
        Check(!SelectIterBatchCaseCPlan(b, 128, 512, 512, DEFAULT_CAPS, t), "bad batch");
    }
    auto caps = DEFAULT_CAPS;
    caps.aicNum = 0;
    Check(!SelectIterBatchCaseCPlan(32, 512, 512, 128, caps, t), "zero cores");
    for (auto field : {&IterBatchCaseCCapacity::l1Bytes, &IterBatchCaseCCapacity::l0ABytes,
                       &IterBatchCaseCCapacity::l0BBytes, &IterBatchCaseCCapacity::l0CBytes}) {
        caps = DEFAULT_CAPS;
        caps.*field = 1023;
        Check(!SelectIterBatchCaseCPlan(32, 512, 512, 128, caps, t), "undersized capacity");
    }
    Check(!SelectIterBatchCaseCPlan(32, 16, 16, 16, DEFAULT_CAPS, t), "paper gate accepted tiny inputs");
    for (uint32_t batch : {32U, 33U}) {
        caps = DEFAULT_CAPS;
        caps.l1Bytes = batch == 32 ? 262144 : 524288;
        Check(SelectIterBatchCaseCPlan(batch, 512, 512, 128, caps, t), "exact paper budget rejected");
        CheckPlan(t, caps);
        --caps.l1Bytes;
        Check(!SelectIterBatchCaseCPlan(batch, 512, 512, 128, caps, t), "paper budget one byte short accepted");
    }
    for (uint32_t cores : {1U, 7U, 32U, 64U}) {
        caps = DEFAULT_CAPS;
        caps.aicNum = cores;
        caps.l0ABytes = 32768; // Exercise asymmetric L0 capacities.
        for (uint32_t batch : {1U, 7U, 32U, 33U, 58U, 128U, UINT32_MAX}) {
            Check(SelectIterBatchCaseCPlan(batch, 511, 511, 127, caps, t), "tail plan missing");
            Check(t.hasTail, "tail flag missing");
            CheckPlan(t, caps);
        }
    }
    std::cout << "PASS: Case C dimension/capacity, tail, input coverage and batch balance boundaries.\n";
}

#ifdef CASE_C_REFERENCE
void CompareReference()
{
    uint32_t checked = 0, admitted = 0;
    bool seen[5]{};
    for (uint32_t batch : {1U, 7U, 32U, 33U, 58U, 128U})
        for (uint32_t m : {64U, 127U, 128U, 256U, 511U, 512U, 1024U})
            for (uint32_t k : {64U, 127U, 256U, 511U, 512U, 1024U})
                for (uint32_t n : {64U, 127U, 128U, 256U, 511U, 512U})
                    for (auto resident :
                         {IterBatchCaseCResident::AUTO, IterBatchCaseCResident::A, IterBatchCaseCResident::B}) {
                        ib::Options o;
                        o.b = batch;
                        o.m = m;
                        o.k = k;
                        o.n = n;
                        o.resident = resident == IterBatchCaseCResident::A ? "a" :
                                     resident == IterBatchCaseCResident::B ? "b" :
                                                                             "auto";
                        ib::Tiling ref;
                        IterBatchCaseCPlan t;
                        const bool expected = ib::MakeResident(o, true, ref);
                        Check(SelectIterBatchCaseCPlan(batch, m, k, n, DEFAULT_CAPS, t, resident) == expected,
                              "reference eligibility differs");
                        ++checked;
                        if (!expected) {
                            continue;
                        }
                        ref.m = m;
                        ref.k = k;
                        ref.n = n;
                        ref.hasTail = ib::HasTail(ref);
                        Check(static_cast<uint32_t>(t.mode) == ref.mode, "mode differs");
#define CHECK_FIELD(field) Check(t.field == ref.field, "reference field differs: " #field)
                        CHECK_FIELD(batch);
                        CHECK_FIELD(m);
                        CHECK_FIELD(k);
                        CHECK_FIELD(n);
                        CHECK_FIELD(blocks);
                        CHECK_FIELD(baseM);
                        CHECK_FIELD(baseN);
                        CHECK_FIELD(baseK);
                        CHECK_FIELD(kL1);
                        CHECK_FIELD(panelM);
                        CHECK_FIELD(panelN);
                        CHECK_FIELD(aRows);
                        CHECK_FIELD(aCols);
                        CHECK_FIELD(bRows);
                        CHECK_FIELD(bCols);
                        CHECK_FIELD(aSlots);
                        CHECK_FIELD(bSlots);
                        CHECK_FIELD(residentPrefetch);
                        CHECK_FIELD(hasTail);
#undef CHECK_FIELD
                        CheckPlan(t, DEFAULT_CAPS);
                        seen[ref.mode] = true;
                        ++admitted;
                    }
    Check(seen[ib::A_K] && seen[ib::B_K] && seen[ib::A_PANEL] && seen[ib::B_PANEL], "missing mode coverage");
    std::cout << "PASS: " << checked << " Case C planner comparisons (" << admitted << " admitted); all four modes.\n";
}
#endif
int main()
{
    Boundaries();
#ifdef CASE_C_REFERENCE
    CompareReference();
#endif
}
