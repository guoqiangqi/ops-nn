/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "grouped_situ_mx_quant_tiling_def.h"
#include "data_utils.h"

#include <cstdint>

// The kernel entry is now a TPL template (optional-input presence dimensions,
// swiglu_mx_quant caliber): include the entry source under __CCE_KT_TEST__ and
// call it with explicit template arguments, same as test_swiglu_mx_quant_apt.
#ifdef __CCE_KT_TEST__
#include "../../../op_kernel/grouped_situ_mx_quant_apt.cpp"
#endif

using namespace std;
using namespace GroupedSituMxQuantOp;

class GroupedSituMxQuantKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "GroupedSituMxQuantKernelTest SetUp" << endl; }
    static void TearDownTestCase() { cout << "GroupedSituMxQuantKernelTest TearDown" << endl; }
};

static void InitTilingData(GroupedSituMxQuantTilingData* tilingData, int64_t totalRows, int64_t epr,
                           int64_t expertTokenCount, float beta, float alpha, int64_t highPrecision)
{
    tilingData->totalElements = totalRows * epr;
    tilingData->outputElementsPerRow = epr;
    tilingData->expertTokenCount = expertTokenCount;
    tilingData->chunkElements = epr < 3072 ? epr : 3072;
    tilingData->beta = beta;
    tilingData->alpha = alpha;
    tilingData->highPrecision = static_cast<int32_t>(highPrecision);
    tilingData->blockSize = 32;
    int64_t groupCount = (epr + 31) / 32;
    tilingData->scaleColNum = (groupCount + 1) / 2 * 2;
}

// Test BF16 basic: 2 experts x 4 rows each = 8 valid rows, EPR=128
TEST_F(GroupedSituMxQuantKernelTest, test_grouped_situ_mx_quant_bf16_basic)
{
    const int64_t totalRows = 8;
    const int64_t epr = 128;
    const int64_t expertTokenCount = 2;

    size_t inputSize = totalRows * epr * 2 * sizeof(uint16_t);
    size_t outputSize = totalRows * epr * sizeof(uint8_t);
    int64_t groupCount = (epr + 31) / 32;
    int64_t scaleColNum = (groupCount + 1) / 2 * 2;
    size_t scaleSize = totalRows * scaleColNum * sizeof(uint8_t);
    size_t tokensSize = expertTokenCount * sizeof(int64_t);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* expertTokens = (uint8_t*)AscendC::GmAlloc(tokensSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* mxscale = (uint8_t*)AscendC::GmAlloc(scaleSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(GroupedSituMxQuantTilingData));

    for (size_t i = 0; i < inputSize; i++) {
        x[i] = static_cast<uint8_t>(rand() % 256);
    }
    int64_t* tokens = reinterpret_cast<int64_t*>(expertTokens);
    tokens[0] = 4;
    tokens[1] = 4;

    GroupedSituMxQuantTilingData* tilingData = reinterpret_cast<GroupedSituMxQuantTilingData*>(tiling);
    InitTilingData(tilingData, totalRows, epr, expertTokenCount, 1.0f, 2.0f, 0);

#undef DTYPE_X
#undef DTYPE_Y
#define DTYPE_X bfloat16_t
#define DTYPE_Y fp8_e4m3fn_t

    auto KernelFunc = [](GM_ADDR x, GM_ADDR expertTokens, GM_ADDR weight, GM_ADDR y, GM_ADDR mxscale, GM_ADDR workspace,
                         GM_ADDR tiling) {
        ::grouped_situ_mx_quant<TPL_HAS_EXPERT_TOKENS, TPL_NO_WEIGHT, TPL_HIGH_PERFORMANCE, TPL_ACTIVATE_NOT_LEFT>(
            x, expertTokens, weight, y, mxscale, workspace, tiling);
    };

    uint32_t blockDim = 24;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFunc, blockDim, x, expertTokens, nullptr, y, mxscale, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(expertTokens);
    AscendC::GmFree(y);
    AscendC::GmFree(mxscale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test sparse semantics: expert_tokens sums to 5 < totalRows=8 (padding skipped),
// zero-token expert included, high_precision on
TEST_F(GroupedSituMxQuantKernelTest, test_grouped_situ_mx_quant_padding_rows)
{
    const int64_t totalRows = 8;
    const int64_t epr = 128;
    const int64_t expertTokenCount = 3;

    size_t inputSize = totalRows * epr * 2 * sizeof(uint16_t);
    size_t outputSize = totalRows * epr * sizeof(uint8_t);
    int64_t groupCount = (epr + 31) / 32;
    int64_t scaleColNum = (groupCount + 1) / 2 * 2;
    size_t scaleSize = totalRows * scaleColNum * sizeof(uint8_t);
    size_t tokensSize = expertTokenCount * sizeof(int64_t);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* expertTokens = (uint8_t*)AscendC::GmAlloc(tokensSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* mxscale = (uint8_t*)AscendC::GmAlloc(scaleSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(GroupedSituMxQuantTilingData));

    for (size_t i = 0; i < inputSize; i++) {
        x[i] = static_cast<uint8_t>(rand() % 256);
    }
    int64_t* tokens = reinterpret_cast<int64_t*>(expertTokens);
    tokens[0] = 2;
    tokens[1] = 0; // zero-token expert contributes no rows
    tokens[2] = 3;

    GroupedSituMxQuantTilingData* tilingData = reinterpret_cast<GroupedSituMxQuantTilingData*>(tiling);
    InitTilingData(tilingData, totalRows, epr, expertTokenCount, 1.0f, 2.0f, 1);

#undef DTYPE_X
#undef DTYPE_Y
#define DTYPE_X bfloat16_t
#define DTYPE_Y fp8_e4m3fn_t

    auto KernelFunc = [](GM_ADDR x, GM_ADDR expertTokens, GM_ADDR weight, GM_ADDR y, GM_ADDR mxscale, GM_ADDR workspace,
                         GM_ADDR tiling) {
        ::grouped_situ_mx_quant<TPL_HAS_EXPERT_TOKENS, TPL_NO_WEIGHT, TPL_HIGH_PRECISION, TPL_ACTIVATE_NOT_LEFT>(
            x, expertTokens, weight, y, mxscale, workspace, tiling);
    };

    uint32_t blockDim = 24;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFunc, blockDim, x, expertTokens, nullptr, y, mxscale, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(expertTokens);
    AscendC::GmFree(y);
    AscendC::GmFree(mxscale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test the recipes chunk boundary EPR=3072 (linked kernel copy is bf16-flavored:
// the tbe source is compiled once with the injected DTYPE macros)
TEST_F(GroupedSituMxQuantKernelTest, test_grouped_situ_mx_quant_epr_3072)
{
    const int64_t totalRows = 2;
    const int64_t epr = 3072;
    const int64_t expertTokenCount = 1;

    size_t inputSize = totalRows * epr * 2 * sizeof(uint16_t);
    size_t outputSize = totalRows * epr * sizeof(uint8_t);
    int64_t groupCount = (epr + 31) / 32;
    int64_t scaleColNum = (groupCount + 1) / 2 * 2;
    size_t scaleSize = totalRows * scaleColNum * sizeof(uint8_t);
    size_t tokensSize = expertTokenCount * sizeof(int64_t);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(inputSize);
    uint8_t* expertTokens = (uint8_t*)AscendC::GmAlloc(tokensSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(outputSize);
    uint8_t* mxscale = (uint8_t*)AscendC::GmAlloc(scaleSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(GroupedSituMxQuantTilingData));

    for (size_t i = 0; i < inputSize; i++) {
        x[i] = static_cast<uint8_t>(rand() % 256);
    }
    int64_t* tokens = reinterpret_cast<int64_t*>(expertTokens);
    tokens[0] = 2;

    GroupedSituMxQuantTilingData* tilingData = reinterpret_cast<GroupedSituMxQuantTilingData*>(tiling);
    InitTilingData(tilingData, totalRows, epr, expertTokenCount, 1.0f, 1.0f, 0);

    auto KernelFunc = [](GM_ADDR x, GM_ADDR expertTokens, GM_ADDR weight, GM_ADDR y, GM_ADDR mxscale, GM_ADDR workspace,
                         GM_ADDR tiling) {
        ::grouped_situ_mx_quant<TPL_HAS_EXPERT_TOKENS, TPL_NO_WEIGHT, TPL_HIGH_PERFORMANCE, TPL_ACTIVATE_NOT_LEFT>(
            x, expertTokens, weight, y, mxscale, workspace, tiling);
    };

    uint32_t blockDim = 24;
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelFunc, blockDim, x, expertTokens, nullptr, y, mxscale, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(expertTokens);
    AscendC::GmFree(y);
    AscendC::GmFree(mxscale);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
