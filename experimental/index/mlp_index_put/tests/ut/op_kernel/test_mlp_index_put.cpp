/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_mlp_index_put.cpp
 * \brief MlpIndexPut kernel UT（x86 CPU 仿真）
 */
#include <unistd.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include <iostream>

#include "gtest/gtest.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "mlp_index_put_tiling_def.h"
#endif

using namespace std;

extern "C" __global__ __aicore__ void mlp_index_put(GM_ADDR value, GM_ADDR indices, GM_ADDR output, GM_ADDR workspace,
                                                    GM_ADDR tiling);

namespace {
// IEEE 754 float -> bf16 位模式转换（截断高 16 位，测试数据为精确整数，无精度损失）
uint16_t FloatToBf16Bits(float value)
{
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

uint32_t CeilDivU32(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// 结构化测试参数，仅包含变化项
struct MlpIndexPutTestParams {
    uint32_t srcRows; // value 第 0 维
    uint32_t hidden;  // 2 维时 value 第 1 维；1 维时视为 1
    uint32_t dstRows; // output 第 0 维
    bool isBf16;
    uint32_t coreNum;
    std::vector<int64_t> indices; // 取值范围 [0, dstRows)，逐行一一对应
};
} // namespace

class mlp_index_put_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "mlp_index_put_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "mlp_index_put_test TearDown\n" << endl; }

    // value 第 i 行所有元素取值为 i*hidden + c + 1；golden 满足 output[indices[i]] = value[i]
    static void RunTest(const MlpIndexPutTestParams& params, uint32_t tilingKey)
    {
        const uint32_t elemBytes = params.isBf16 ? 2 : 4;
        const uint32_t M = params.srcRows;
        const uint32_t D = params.hidden;
        const uint32_t dst = params.dstRows;
        const uint32_t coreNum = params.coreNum;

        const size_t valueBytes = static_cast<size_t>(M) * D * elemBytes + 64;
        const size_t idxBytes = static_cast<size_t>(M) * sizeof(int64_t) + 64;
        const size_t outBytes = static_cast<size_t>(dst) * D * elemBytes + 64;
        const size_t workspaceBytes = 18 * 1024 * 1024;

        uint8_t* valueGM = (uint8_t*)AscendC::GmAlloc(valueBytes);
        uint8_t* indicesGM = (uint8_t*)AscendC::GmAlloc(idxBytes);
        uint8_t* outputGM = (uint8_t*)AscendC::GmAlloc(outBytes);
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceBytes);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(IndexPutTilingData));

        ASSERT_NE(valueGM, nullptr);
        ASSERT_NE(indicesGM, nullptr);
        ASSERT_NE(outputGM, nullptr);
        ASSERT_NE(workspace, nullptr);
        ASSERT_NE(tiling, nullptr);

        memset(valueGM, 0, valueBytes);
        memset(indicesGM, 0, idxBytes);
        memset(outputGM, 0, outBytes);
        memset(workspace, 0, workspaceBytes);
        memset(tiling, 0, sizeof(IndexPutTilingData));

        // 构造 host 数据
        vector<int64_t> indicesData(M);
        vector<uint8_t> valueData(static_cast<size_t>(M) * D * elemBytes);
        for (uint32_t i = 0; i < M; ++i) {
            indicesData[i] = params.indices[i];
            for (uint32_t c = 0; c < D; ++c) {
                float v = static_cast<float>(i * D + c + 1);
                if (params.isBf16) {
                    uint16_t bits = FloatToBf16Bits(v);
                    memcpy(&valueData[(static_cast<size_t>(i) * D + c) * elemBytes], &bits, elemBytes);
                } else {
                    memcpy(&valueData[(static_cast<size_t>(i) * D + c) * elemBytes], &v, elemBytes);
                }
            }
        }
        memcpy(indicesGM, indicesData.data(), static_cast<size_t>(M) * sizeof(int64_t));
        memcpy(valueGM, valueData.data(), valueData.size());

        // 构造 golden：逐行拷贝到 indices 指定的目标行
        vector<uint8_t> golden(static_cast<size_t>(dst) * D * elemBytes, 0);
        for (uint32_t i = 0; i < M; ++i) {
            size_t srcOff = static_cast<size_t>(i) * D * elemBytes;
            size_t dstOff = static_cast<size_t>(indicesData[i]) * D * elemBytes;
            memcpy(&golden[dstOff], &valueData[srcOff], static_cast<size_t>(D) * elemBytes);
        }

        // 配置 Tiling
        IndexPutTilingData* tilingData = reinterpret_cast<IndexPutTilingData*>(tiling);
        tilingData->totalRows = M;
        tilingData->hiddenState = D * elemBytes;
        tilingData->copyTimesPerRow = CeilDivU32(tilingData->hiddenState, 180 * 1024);
        tilingData->usedCoreNum = coreNum;

        ICPU_SET_TILING_KEY(tilingKey);
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(mlp_index_put, coreNum, valueGM, indicesGM, outputGM, workspace, tiling);

        vector<uint8_t> result(golden.size(), 0);
        memcpy(result.data(), outputGM, golden.size());
        for (size_t i = 0; i < result.size(); ++i) {
            EXPECT_EQ(result[i], golden[i]) << "output byte index: " << i;
        }

        AscendC::GmFree(outputGM);
        AscendC::GmFree(workspace);
        AscendC::GmFree(valueGM);
        AscendC::GmFree(indicesGM);
        AscendC::GmFree(tiling);
    }
};

// float，2 维，多核
TEST_F(mlp_index_put_test, mlp_index_put_float_2d_multi_core)
{
    MlpIndexPutTestParams params;
    params.srcRows = 6;
    params.hidden = 8;
    params.dstRows = 8;
    params.isBf16 = false;
    params.coreNum = 2;
    params.indices = {3, 1, 7, 0, 5, 2};
    RunTest(params, 0);
}

// bf16，2 维，多核
TEST_F(mlp_index_put_test, mlp_index_put_bf16_2d_multi_core)
{
    MlpIndexPutTestParams params;
    params.srcRows = 6;
    params.hidden = 8;
    params.dstRows = 8;
    params.isBf16 = true;
    params.coreNum = 2;
    params.indices = {3, 1, 7, 0, 5, 2};
    RunTest(params, 0);
}

// float，2 维，单核，列维度非 32B 对齐（hidden=5）
TEST_F(mlp_index_put_test, mlp_index_put_float_2d_unaligned_single_core)
{
    MlpIndexPutTestParams params;
    params.srcRows = 5;
    params.hidden = 5;
    params.dstRows = 6;
    params.isBf16 = false;
    params.coreNum = 1;
    params.indices = {4, 0, 2, 5, 1};
    RunTest(params, 0);
}

// bf16，1 维（hidden 视为 1），单核
TEST_F(mlp_index_put_test, mlp_index_put_bf16_1d_single_core)
{
    MlpIndexPutTestParams params;
    params.srcRows = 4;
    params.hidden = 1;
    params.dstRows = 5;
    params.isBf16 = true;
    params.coreNum = 1;
    params.indices = {2, 0, 3, 1};
    RunTest(params, 0);
}
