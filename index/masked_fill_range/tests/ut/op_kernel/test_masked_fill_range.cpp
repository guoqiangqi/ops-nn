/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <unistd.h>
#include <cstdint>
#include <cstring>
#include <array>
#include <vector>
#include <iostream>
#include <string>

#include "gtest/gtest.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "masked_fill_range_tiling_def.h"
#endif

using namespace std;

extern "C" __global__ __aicore__ void masked_fill_range(GM_ADDR x, GM_ADDR start, GM_ADDR end,
                                                        GM_ADDR value, GM_ADDR y,
                                                        GM_ADDR workspace, GM_ADDR tiling);

class masked_fill_range_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "masked_fill_range_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "masked_fill_range_test TearDown" << endl; }
};

TEST_F(masked_fill_range_test, test_2d_float32_two_ranges)
{
    constexpr uint64_t N = 4;
    constexpr uint64_t D = 16;
    constexpr uint64_t numRanges = 2;
    constexpr uint32_t numBlocks = 2;

    size_t xByteSize = N * D * sizeof(float);
    size_t startByteSize = numRanges * N * sizeof(int32_t);
    size_t endByteSize = numRanges * N * sizeof(int32_t);
    size_t valueByteSize = numRanges * sizeof(float);
    size_t yByteSize = N * D * sizeof(float);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* start = (uint8_t*)AscendC::GmAlloc(startByteSize);
    uint8_t* end = (uint8_t*)AscendC::GmAlloc(endByteSize);
    uint8_t* value = (uint8_t*)AscendC::GmAlloc(valueByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(MaskedFillRangeTilingData));

    float* xData = reinterpret_cast<float*>(x);
    for (uint64_t i = 0; i < N * D; i++) {
        xData[i] = static_cast<float>(i);
    }

    int32_t* startData = reinterpret_cast<int32_t*>(start);
    int32_t* endData = reinterpret_cast<int32_t*>(end);
    for (uint64_t n = 0; n < N; n++) {
        startData[0 * N + n] = 2;
        endData[0 * N + n] = 5;
        startData[1 * N + n] = 8;
        endData[1 * N + n] = 12;
    }

    float* valueData = reinterpret_cast<float*>(value);
    valueData[0] = 100.0f;
    valueData[1] = 200.0f;

    MaskedFillRangeTilingData* td = reinterpret_cast<MaskedFillRangeTilingData*>(tiling);
    td->coreNum = numBlocks;
    td->batchSize = N;
    td->dimSize = D;
    td->numRanges = numRanges;
    td->totalElements = N * D;
    td->dtypeSize = sizeof(float);
    td->frontCoreNum = numBlocks;
    td->frontCoreBatch = N / numBlocks;
    td->tailCoreBatch = 0;
    td->ubSize = 196608;

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(masked_fill_range, numBlocks, x, start, end, value, y, workspace, tiling);

    float* yData = reinterpret_cast<float*>(y);
    for (uint64_t n = 0; n < N; n++) {
        for (uint64_t d = 0; d < D; d++) {
            float expected;
            if (d >= 2 && d < 5) {
                expected = 100.0f;
            } else if (d >= 8 && d < 12) {
                expected = 200.0f;
            } else {
                expected = static_cast<float>(n * D + d);
            }
            EXPECT_FLOAT_EQ(yData[n * D + d], expected)
                << "Mismatch at [" << n << ", " << d << "]";
        }
    }

    AscendC::GmFree(x);
    AscendC::GmFree(start);
    AscendC::GmFree(end);
    AscendC::GmFree(value);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(masked_fill_range_test, test_1d_float32_single_range)
{
    constexpr uint64_t N = 1;
    constexpr uint64_t D = 32;
    constexpr uint64_t numRanges = 1;
    constexpr uint32_t numBlocks = 1;

    size_t xByteSize = N * D * sizeof(float);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* start = (uint8_t*)AscendC::GmAlloc(numRanges * N * sizeof(int32_t));
    uint8_t* end = (uint8_t*)AscendC::GmAlloc(numRanges * N * sizeof(int32_t));
    uint8_t* value = (uint8_t*)AscendC::GmAlloc(numRanges * sizeof(float));
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(MaskedFillRangeTilingData));

    float* xData = reinterpret_cast<float*>(x);
    for (uint64_t i = 0; i < D; i++) {
        xData[i] = static_cast<float>(i + 1);
    }

    reinterpret_cast<int32_t*>(start)[0] = 4;
    reinterpret_cast<int32_t*>(end)[0] = 20;
    reinterpret_cast<float*>(value)[0] = -1.0f;

    MaskedFillRangeTilingData* td = reinterpret_cast<MaskedFillRangeTilingData*>(tiling);
    td->coreNum = numBlocks;
    td->batchSize = N;
    td->dimSize = D;
    td->numRanges = numRanges;
    td->totalElements = N * D;
    td->dtypeSize = sizeof(float);
    td->frontCoreNum = 1;
    td->frontCoreBatch = 1;
    td->tailCoreBatch = 0;
    td->ubSize = 196608;

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(masked_fill_range, numBlocks, x, start, end, value, y, workspace, tiling);

    float* yData = reinterpret_cast<float*>(y);
    for (uint64_t d = 0; d < D; d++) {
        float expected = (d >= 4 && d < 20) ? -1.0f : static_cast<float>(d + 1);
        EXPECT_FLOAT_EQ(yData[d], expected) << "Mismatch at d=" << d;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(start);
    AscendC::GmFree(end);
    AscendC::GmFree(value);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
