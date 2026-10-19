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
 * \file test_mlp_split_dim1_concat.cpp
 * \brief MlpSplitDim1Concat kernel UT（x86 CPU 仿真）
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
#include "mlp_split_dim1_concat_tiling_def.h"
#endif

using namespace std;

extern "C" __global__ __aicore__ void mlp_split_dim1_concat(GM_ADDR input, GM_ADDR out, GM_ADDR workspace,
                                                            GM_ADDR tiling);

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
        return sign; // 下溢为0
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00); // inf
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

uint16_t ToBits(float value, bool isBf16) { return isBf16 ? FloatToBf16Bits(value) : FloatToFp16Bits(value); }

// 结构化测试参数，仅包含变化项
struct MlpSplitDim1ConcatTestParams {
    int64_t R; // 输入行数
    int64_t C; // 输入列数
    int64_t splitNum;
    bool isBf16; // 数据类型：true-bf16, false-fp16
    int64_t coreNum;
};
} // namespace

class mlp_split_dim1_concat_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "mlp_split_dim1_concat_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "mlp_split_dim1_concat_test TearDown\n" << endl; }

    // input 元素值取 (index % 97)，在 fp16/bf16 下均可精确表示。
    // golden：out[j * R + i][k] = input[i][j * outCols + k]
    static void RunTest(const MlpSplitDim1ConcatTestParams& params, int tilingKey)
    {
        const size_t kElemBytes = 2; // fp16/bf16
        const size_t kWorkspaceSize = 1024;

        const int64_t R = params.R;
        const int64_t C = params.C;
        const int64_t splitNum = params.splitNum;
        const int64_t coreNum = params.coreNum;
        const int64_t outRows = R * splitNum;
        const int64_t outCols = C / splitNum;

        const size_t inSize = static_cast<size_t>(R * C) * kElemBytes;
        const size_t outSize = static_cast<size_t>(outRows * outCols) * kElemBytes;

        uint8_t* inputGM = (uint8_t*)AscendC::GmAlloc(inSize);
        uint8_t* outGM = (uint8_t*)AscendC::GmAlloc(outSize);
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kWorkspaceSize);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SplitDim1ConcatTilingData));

        // 构造 host 数据
        vector<uint16_t> inputData(static_cast<size_t>(R * C));
        for (int64_t r = 0; r < R; ++r) {
            for (int64_t c = 0; c < C; ++c) {
                float value = static_cast<float>((r * C + c) % 97);
                inputData[static_cast<size_t>(r * C + c)] = ToBits(value, params.isBf16);
            }
        }
        memcpy(inputGM, inputData.data(), inSize);
        memset(outGM, 0, outSize);

        // 配置 Tiling 参数（与 host tiling 公式一致）
        const int64_t rowSplit = (R + coreNum - 1) / coreNum;
        const int64_t remainCoreNum = rowSplit * coreNum - R;
        const int64_t formerCoreNum = coreNum - remainCoreNum;

        SplitDim1ConcatTilingData* tilingData = reinterpret_cast<SplitDim1ConcatTilingData*>(tiling);
        tilingData->formerCoreNum = static_cast<uint32_t>(formerCoreNum);
        tilingData->remainCoreNum = static_cast<uint32_t>(remainCoreNum);
        tilingData->inputRows = static_cast<uint32_t>(R);
        tilingData->inputCols = static_cast<uint32_t>(C);
        tilingData->outputRows = static_cast<uint32_t>(outRows);
        tilingData->outputCols = static_cast<uint32_t>(outCols);
        tilingData->rowSplit = static_cast<uint32_t>(rowSplit);
        tilingData->tailRowSplit = static_cast<uint32_t>(rowSplit - 1);
        tilingData->usedCoreNum = static_cast<uint32_t>(coreNum);
        tilingData->splitNum = static_cast<uint32_t>(splitNum);
        tilingData->splitDim = 1;

        // 执行 Kernel
        ICPU_SET_TILING_KEY(tilingKey);
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(mlp_split_dim1_concat, static_cast<uint32_t>(coreNum), inputGM, outGM, workspace, tiling);

        // golden：按 op 语义对输入做 split(1)+concat(0)
        vector<uint16_t> outResult(static_cast<size_t>(outRows * outCols), 0);
        memcpy(outResult.data(), outGM, outSize);
        for (int64_t j = 0; j < splitNum; ++j) {
            for (int64_t i = 0; i < R; ++i) {
                for (int64_t k = 0; k < outCols; ++k) {
                    uint16_t expect = inputData[static_cast<size_t>(i * C + j * outCols + k)];
                    uint16_t actual = outResult[static_cast<size_t>((j * R + i) * outCols + k)];
                    EXPECT_EQ(actual, expect) << "out index: " << ((j * R + i) * outCols + k);
                }
            }
        }

        AscendC::GmFree(tiling);
        AscendC::GmFree(workspace);
        AscendC::GmFree(outGM);
        AscendC::GmFree(inputGM);
    }
};

// tilingKey 0: bf16，N=2，多核
TEST_F(mlp_split_dim1_concat_test, mlp_split_dim1_concat_kernel_test_bf16)
{
    MlpSplitDim1ConcatTestParams params = {.R = 4, .C = 32, .splitNum = 2, .isBf16 = true, .coreNum = 2};
    RunTest(params, 0);
}

// tilingKey 1: fp16，N=2，多核
TEST_F(mlp_split_dim1_concat_test, mlp_split_dim1_concat_kernel_test_fp16)
{
    MlpSplitDim1ConcatTestParams params = {.R = 4, .C = 32, .splitNum = 2, .isBf16 = false, .coreNum = 2};
    RunTest(params, 1);
}

// tilingKey 1: fp16，N=4，多核
TEST_F(mlp_split_dim1_concat_test, mlp_split_dim1_concat_kernel_test_fp16_split4)
{
    MlpSplitDim1ConcatTestParams params = {.R = 4, .C = 64, .splitNum = 4, .isBf16 = false, .coreNum = 4};
    RunTest(params, 1);
}

// tilingKey 0: bf16，单核
TEST_F(mlp_split_dim1_concat_test, mlp_split_dim1_concat_kernel_test_bf16_single_core)
{
    MlpSplitDim1ConcatTestParams params = {.R = 4, .C = 32, .splitNum = 2, .isBf16 = true, .coreNum = 1};
    RunTest(params, 0);
}
