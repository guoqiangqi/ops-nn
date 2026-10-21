// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Host-only boundary checks; no Ascend instruction/timing emulation.
#include <iostream>
#include "iterbatch_case_a_sdk_mock.h"
#include "matmul/batch_mat_mul_v3/op_host/op_tiling/arch35/batch_matmul_v3_iterbatch_case_a_plan.h"
#include "matmul/batch_mat_mul_v3/op_kernel/arch35/batch_mat_mul_v3_iterbatch_case_a.h"

using namespace AscendC;
using namespace optiling::batch_matmul_v3_advanced;
using namespace BatchMatMulV3Advanced;

int main()
{
    IterBatchCaseATile tile;
    for (uint64_t bad : std::initializer_list<uint64_t>{0, 65521, 65536, (1ULL << 32) + 16, UINT64_MAX}) {
        for (int axis = 0; axis < 3; ++axis) {
            uint64_t dims[] = {16, 16, 16};
            dims[axis] = bad;
            tile = {16, 16, 16};
            Check(!SelectIterBatchCaseATile(dims[0], dims[1], dims[2], 65536, 65536, 262144, tile),
                  "invalid/wide dimension accepted");
            Check(tile.baseM == 0 && tile.baseN == 0 && tile.baseK == 0, "failed plan not cleared");
        }
    }
    for (int axis = 0; axis < 3; ++axis) {
        uint64_t caps[] = {1024, 1024, 1024};
        Check(SelectIterBatchCaseATile(1, 1, 1, caps[0], caps[1], caps[2], tile), "exact minimum capacity");
        --caps[axis];
        Check(!SelectIterBatchCaseATile(1, 1, 1, caps[0], caps[1], caps[2], tile), "undersized L0 accepted");
        uint64_t dims[] = {16, 16, 16};
        dims[axis] = 65520;
        Check(SelectIterBatchCaseATile(dims[0], dims[1], dims[2], 65536, 65536, 262144, tile),
              "maximum dimension rejected");
    }

    BatchMatMulV3IterBatchBasicTilingData valid;
    valid.m = valid.n = valid.k = 128;
    valid.b = 32;
    valid.baseM = valid.baseN = valid.baseK = 64;
    Check(CanRunIterBatchCaseA(valid), "valid guard baseline");
    auto reject = [](const auto& t) { Check(!CanRunIterBatchCaseA(t), "invalid tiling accepted"); };
    for (auto field : {&BatchMatMulV3IterBatchBasicTilingData::m, &BatchMatMulV3IterBatchBasicTilingData::n,
                       &BatchMatMulV3IterBatchBasicTilingData::k}) {
        for (uint32_t bad : {0U, 65521U, UINT32_MAX}) { auto t = valid; t.*field = bad; reject(t); }
    }
    for (auto field : {&BatchMatMulV3IterBatchBasicTilingData::baseM, &BatchMatMulV3IterBatchBasicTilingData::baseN,
                       &BatchMatMulV3IterBatchBasicTilingData::baseK}) {
        for (uint32_t bad : {0U, 15U, 48U, 256U, 4096U}) { auto t = valid; t.*field = bad; reject(t); }
    }
    for (auto field : {&BatchMatMulV3IterBatchBasicTilingData::iterBatchL1,
                       &BatchMatMulV3IterBatchBasicTilingData::iterBatchL0}) {
        for (uint32_t bad : {0U, 2U}) { auto t = valid; t.*field = bad; reject(t); }
    }
    for (uint32_t b : {0U, 33U}) { auto t = valid; t.b = b; reject(t); }
    auto t = valid; t.innerBatch = 1; reject(t);
    blocks = 16; reject(valid); blocks = 32;
    t = valid; t.m = t.n = 256; t.k = 512;
    Check(CanRunIterBatchCaseA(t), "exact L1 capacity");
    t.m += 16; t.baseM = 16; reject(t);
    t = valid; t.m = t.baseM = 512; reject(t); // L0A overflow, L1 still fits.
    t = valid; t.n = t.baseN = 512; reject(t); // L0B overflow.
    t = valid; t.m = t.n = t.baseM = t.baseN = 512; t.k = t.baseK = 16; reject(t); // L0C overflow.

    // Tiny/tail matrices and changing core counts, including inactive cores.
    for (uint32_t m : {1U, 15U, 17U}) for (uint32_t n : {1U, 15U, 17U})
    for (uint32_t k : {1U, 15U, 17U}) for (uint32_t core : {0U, 1U, 7U}) {
        Check(SelectIterBatchCaseATile(m, n, k, 65536, 65536, 262144, tile), "tiny plan");
        t = {}; t.m = m; t.n = n; t.k = k;
        t.baseM = tile.baseM; t.baseN = tile.baseN; t.baseK = tile.baseK;
        Reset(1, m, k, n, core); blocks = 8;
        Check(CanRunIterBatchCaseA(t), "tiny guard");
        RunIterBatchCaseA<half>((GM_ADDR)gmA, (GM_ADDR)gmB, (GM_ADDR)gmC, t);
        Drained();
        Check(trace.size() > 1 || core != 0, "active core did no work");
        Check(core == 0 || trace.size() == 1, "inactive core accessed memory");
    }
    std::cout << "PASS: planner width/capacity, kernel guard and tiny/tail/inactive-core boundaries.\n";
}
