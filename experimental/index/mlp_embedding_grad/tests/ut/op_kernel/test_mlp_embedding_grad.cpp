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
 * \file test_mlp_embedding_grad.cpp
 * \brief MlpEmbeddingGrad kernel UT（x86 CPU 仿真）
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
#include "mlp_embedding_grad_tiling_def.h"
#endif

using namespace std;

extern "C" __global__ __aicore__ void mlp_embedding_grad(GM_ADDR sortedIndex, GM_ADDR indice, GM_ADDR gradIn,
                                                         GM_ADDR gradOut, GM_ADDR workspace, GM_ADDR tiling);

namespace {
// IEEE 754 float -> fp16 位模式转换（宿主侧构造数据用，round to nearest even）
uint16_t FloatToFp16Bits(float value)
{
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000);
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = bits & 0x7FFFFF;
    if (exp <= 0) {
        return sign;
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00);
    }
    uint16_t half = static_cast<uint16_t>(sign | (exp << 10) | (mantissa >> 13));
    uint32_t roundBits = mantissa & 0x1FFF;
    if (roundBits > 0x1000 || (roundBits == 0x1000 && (half & 1) != 0)) {
        half++;
    }
    return half;
}

// IEEE 754 float -> bf16 位模式转换（截断高16位，测试数据为精确整数，无精度损失）
uint16_t FloatToBf16Bits(float value)
{
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

uint16_t FloatToElemBits(float value, bool isBf16) { return isBf16 ? FloatToBf16Bits(value) : FloatToFp16Bits(value); }

uint32_t CeilDivU32(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// 结构化测试参数，仅包含变化项
struct MlpEmbeddingGradTestParams {
    uint32_t numWeights;
    uint32_t cols;
    bool isBf16;
    uint32_t optZero;
    std::vector<int32_t> sortedIndex; // 已升序排列、取值在 [0, numWeights)
    std::vector<int32_t> indice;      // argsort 结果（本用例使用恒等映射）
};
} // namespace

class mlp_embedding_grad_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "mlp_embedding_grad_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "mlp_embedding_grad_test TearDown\n" << endl; }

    // gradIn 第 j 行所有元素取值为 j+1；indice 为恒等映射时，
    // gradOut[w] = sum_{j: sortedIndex[j] == w} gradIn[j]。
    static void RunTest(const MlpEmbeddingGradTestParams& params, uint32_t tilingKey, uint32_t coreNum)
    {
        const size_t kElemBytes = 2; // fp16/bf16
        const uint32_t M = static_cast<uint32_t>(params.sortedIndex.size());
        const uint32_t D = params.cols;
        const uint32_t numWeights = params.numWeights;

        const size_t gradInBytes = static_cast<size_t>(M) * D * kElemBytes + 64;
        const size_t idxBytes = static_cast<size_t>(M) * sizeof(int32_t) + 64;
        const size_t gradOutBytes = static_cast<size_t>(numWeights) * D * kElemBytes + 64;

        const size_t byteOneRow = static_cast<size_t>(D) * sizeof(float);
        const size_t byteOneRowAligned = (byteOneRow + 511) / 512 * 512;
        const size_t workspaceBytes = 16 * 1024 * 1024 + (coreNum + 4) * byteOneRowAligned + 1024;

        uint8_t* sortedIndexGM = (uint8_t*)AscendC::GmAlloc(idxBytes);
        uint8_t* indiceGM = (uint8_t*)AscendC::GmAlloc(idxBytes);
        uint8_t* gradInGM = (uint8_t*)AscendC::GmAlloc(gradInBytes);
        uint8_t* gradOutGM = (uint8_t*)AscendC::GmAlloc(gradOutBytes);
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceBytes);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(MlpEmbeddingGradTilingData));

        ASSERT_NE(sortedIndexGM, nullptr);
        ASSERT_NE(indiceGM, nullptr);
        ASSERT_NE(gradInGM, nullptr);
        ASSERT_NE(gradOutGM, nullptr);
        ASSERT_NE(workspace, nullptr);
        ASSERT_NE(tiling, nullptr);

        memset(sortedIndexGM, 0, idxBytes);
        memset(indiceGM, 0, idxBytes);
        memset(gradInGM, 0, gradInBytes);
        memset(gradOutGM, 0, gradOutBytes);
        memset(workspace, 0, workspaceBytes);
        memset(tiling, 0, sizeof(MlpEmbeddingGradTilingData));

        // 构造 host 数据
        vector<int32_t> sortedIndexData(M);
        vector<int32_t> indiceData(M);
        vector<uint16_t> gradInData(static_cast<size_t>(M) * D);
        for (uint32_t j = 0; j < M; ++j) {
            sortedIndexData[j] = params.sortedIndex[j];
            indiceData[j] = params.indice[j];
            for (uint32_t c = 0; c < D; ++c) {
                gradInData[static_cast<size_t>(j) * D + c] = FloatToElemBits(static_cast<float>(j + 1), params.isBf16);
            }
        }
        memcpy(sortedIndexGM, sortedIndexData.data(), static_cast<size_t>(M) * sizeof(int32_t));
        memcpy(indiceGM, indiceData.data(), static_cast<size_t>(M) * sizeof(int32_t));
        memcpy(gradInGM, gradInData.data(), static_cast<size_t>(M) * D * kElemBytes);

        // 构造 golden：相同 id 的行按 float 累加后统一转换回目标 dtype
        vector<uint16_t> golden(static_cast<size_t>(numWeights) * D, 0);
        vector<float> goldenFp32(static_cast<size_t>(numWeights) * D, 0.0f);
        for (uint32_t j = 0; j < M; ++j) {
            uint32_t w = static_cast<uint32_t>(sortedIndexData[j]);
            for (uint32_t c = 0; c < D; ++c) {
                goldenFp32[static_cast<size_t>(w) * D + c] += static_cast<float>(j + 1);
            }
        }
        for (size_t i = 0; i < goldenFp32.size(); ++i) {
            golden[i] = FloatToElemBits(goldenFp32[i], params.isBf16);
        }

        // 配置 Tiling
        MlpEmbeddingGradTilingData* tilingData = reinterpret_cast<MlpEmbeddingGradTilingData*>(tiling);
        tilingData->outRowSplit = CeilDivU32(numWeights, coreNum);
        tilingData->outTailRowSplit = tilingData->outRowSplit - 1;
        tilingData->outRemainCoreNum = tilingData->outRowSplit * coreNum - numWeights;
        tilingData->outFormerCoreNum = coreNum - tilingData->outRemainCoreNum;
        tilingData->numWeights = numWeights;
        tilingData->usedCoreNum = coreNum;
        tilingData->cols = D;
        tilingData->indiceRows = M;
        tilingData->optZero = params.optZero;

        ICPU_SET_TILING_KEY(tilingKey);
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(mlp_embedding_grad, coreNum, sortedIndexGM, indiceGM, gradInGM, gradOutGM, workspace, tiling);

        vector<uint16_t> result(static_cast<size_t>(numWeights) * D, 0);
        memcpy(result.data(), gradOutGM, static_cast<size_t>(numWeights) * D * kElemBytes);
        for (size_t i = 0; i < result.size(); ++i) {
            EXPECT_EQ(result[i], golden[i]) << "gradOut index: " << i;
        }

        AscendC::GmFree(gradOutGM);
        AscendC::GmFree(workspace);
        AscendC::GmFree(gradInGM);
        AscendC::GmFree(indiceGM);
        AscendC::GmFree(sortedIndexGM);
        AscendC::GmFree(tiling);
    }
};

// bf16，optZero=1，多核，含 token id=0 特殊路径
TEST_F(mlp_embedding_grad_test, mlp_embedding_grad_bf16_opt_zero)
{
    MlpEmbeddingGradTestParams params;
    params.numWeights = 6;
    params.cols = 8;
    params.isBf16 = true;
    params.optZero = 1;
    params.sortedIndex = {0, 0, 1, 2, 2, 3, 3, 3};
    params.indice = {0, 1, 2, 3, 4, 5, 6, 7};
    RunTest(params, 0, 2);
}

// fp16，optZero=0，多核，token id=0 走通用路径
TEST_F(mlp_embedding_grad_test, mlp_embedding_grad_fp16_no_opt_zero)
{
    MlpEmbeddingGradTestParams params;
    params.numWeights = 6;
    params.cols = 8;
    params.isBf16 = false;
    params.optZero = 0;
    params.sortedIndex = {0, 0, 1, 2, 2, 3, 3, 3};
    params.indice = {0, 1, 2, 3, 4, 5, 6, 7};
    RunTest(params, 1, 2);
}

// fp16，optZero=1，单核，列维度非 32B 对齐（cols=5）
TEST_F(mlp_embedding_grad_test, mlp_embedding_grad_fp16_unaligned_single_core)
{
    MlpEmbeddingGradTestParams params;
    params.numWeights = 4;
    params.cols = 5;
    params.isBf16 = false;
    params.optZero = 1;
    params.sortedIndex = {0, 0, 1, 2, 2, 2};
    params.indice = {0, 1, 2, 3, 4, 5};
    RunTest(params, 1, 1);
}

// bf16，optZero=0，单核
TEST_F(mlp_embedding_grad_test, mlp_embedding_grad_bf16_no_opt_zero_single_core)
{
    MlpEmbeddingGradTestParams params;
    params.numWeights = 4;
    params.cols = 8;
    params.isBf16 = true;
    params.optZero = 0;
    params.sortedIndex = {0, 0, 1, 2, 2, 2};
    params.indice = {0, 1, 2, 3, 4, 5};
    RunTest(params, 0, 1);
}
