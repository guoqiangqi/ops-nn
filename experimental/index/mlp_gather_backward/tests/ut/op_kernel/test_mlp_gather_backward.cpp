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
 * \file test_mlp_gather_backward.cpp
 * \brief MlpGatherBackward kernel UT（x86 CPU 仿真）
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
#include "mlp_gather_backward_tiling_def.h"
#endif

using namespace std;

extern "C" __global__ __aicore__ void mlp_gather_backward(GM_ADDR grady, GM_ADDR idx, GM_ADDR gradx, GM_ADDR workspace,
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

// dtype: 0=fp16, 1=bf16, 2=fp32
int ElemBytes(int dtype) { return (dtype == 2) ? 4 : 2; }

void PutElem(uint8_t* buffer, size_t elemIdx, float value, int dtype)
{
    if (dtype == 2) {
        memcpy(buffer + elemIdx * sizeof(float), &value, sizeof(float));
    } else {
        uint16_t bits = (dtype == 1) ? FloatToBf16Bits(value) : FloatToFp16Bits(value);
        memcpy(buffer + elemIdx * sizeof(uint16_t), &bits, sizeof(uint16_t));
    }
}

uint32_t CeilDivU32(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

// 结构化测试参数，仅包含变化项
struct MlpGatherBackwardTestParams {
    uint32_t totalRows; // grady 行数 / idx 长度
    uint32_t cols;      // 列维度
    uint32_t topk;      // 聚合因子
    int dtype;          // 0=fp16, 1=bf16, 2=fp32
};
} // namespace

class mlp_gather_backward_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "mlp_gather_backward_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "mlp_gather_backward_test TearDown\n" << endl; }

    // idx 为 (h*5+1)%M 生成的置换；grady 第 h 行所有元素取值为 h+1。
    // 反向语义：gradx[i] = sum_{h: idx[h]/topk == i} grady[h]。
    static void RunTest(const MlpGatherBackwardTestParams& params, uint32_t tilingKey, uint32_t coreNumIn)
    {
        const uint32_t M = params.totalRows;
        const uint32_t D = params.cols;
        const uint32_t topk = params.topk;
        const int dtype = params.dtype;
        const int elemBytes = ElemBytes(dtype);
        const uint32_t outRows = M / topk;

        uint32_t coreNum = coreNumIn;
        if (outRows < coreNum) {
            coreNum = outRows;
        }

        const size_t gradyBytes = static_cast<size_t>(M) * D * elemBytes + 64;
        const size_t idxBytes = static_cast<size_t>(M) * sizeof(int32_t) + 64;
        const size_t gradxBytes = static_cast<size_t>(outRows) * D * elemBytes + 64;
        // topk>1 时 kernel 使用 user workspace 保存 totalRows 个 int32 的 reMap；
        // CPU 仿真下 GetUserWorkspace 返回传入指针，直接按 tiling 计算的系统区 + 需求分配。
        const size_t workspaceBytes = 16 * 1024 * 1024 + static_cast<size_t>(M) * sizeof(int32_t) + 4096;

        uint8_t* gradyGM = (uint8_t*)AscendC::GmAlloc(gradyBytes);
        uint8_t* idxGM = (uint8_t*)AscendC::GmAlloc(idxBytes);
        uint8_t* gradxGM = (uint8_t*)AscendC::GmAlloc(gradxBytes);
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceBytes);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(GatherBackwardTilingData));

        ASSERT_NE(gradyGM, nullptr);
        ASSERT_NE(idxGM, nullptr);
        ASSERT_NE(gradxGM, nullptr);
        ASSERT_NE(workspace, nullptr);
        ASSERT_NE(tiling, nullptr);

        memset(gradyGM, 0, gradyBytes);
        memset(idxGM, 0, idxBytes);
        memset(gradxGM, 0, gradxBytes);
        memset(workspace, 0, workspaceBytes);
        memset(tiling, 0, sizeof(GatherBackwardTilingData));

        // 构造 host 数据
        vector<int32_t> idxData(M);
        vector<uint8_t> gradyData(static_cast<size_t>(M) * D * elemBytes, 0);
        for (uint32_t h = 0; h < M; ++h) {
            idxData[h] = static_cast<int32_t>((h * 5 + 1) % M);
            for (uint32_t c = 0; c < D; ++c) {
                PutElem(gradyData.data(), static_cast<size_t>(h) * D + c, static_cast<float>(h + 1), dtype);
            }
        }
        memcpy(gradyGM, gradyData.data(), static_cast<size_t>(M) * D * elemBytes);
        memcpy(idxGM, idxData.data(), static_cast<size_t>(M) * sizeof(int32_t));

        // 构造 golden
        vector<float> gradxGoldenFp32(static_cast<size_t>(outRows) * D, 0.0f);
        for (uint32_t h = 0; h < M; ++h) {
            uint32_t outRow = static_cast<uint32_t>(idxData[h]) / topk;
            for (uint32_t c = 0; c < D; ++c) {
                gradxGoldenFp32[static_cast<size_t>(outRow) * D + c] += static_cast<float>(h + 1);
            }
        }
        vector<uint8_t> gradxGolden(static_cast<size_t>(outRows) * D * elemBytes, 0);
        for (size_t i = 0; i < gradxGoldenFp32.size(); ++i) {
            PutElem(gradxGolden.data(), i, gradxGoldenFp32[i], dtype);
        }

        // 配置 Tiling（与 host TilingFunc 一致）
        GatherBackwardTilingData* tilingData = reinterpret_cast<GatherBackwardTilingData*>(tiling);
        tilingData->outRowSplit = CeilDivU32(outRows, coreNum);
        tilingData->outTailRowSplit = tilingData->outRowSplit - 1;
        tilingData->outRemainCoreNum = tilingData->outRowSplit * coreNum - outRows;
        tilingData->outFormerCoreNum = coreNum - tilingData->outRemainCoreNum;
        tilingData->usedCoreNum = coreNum;
        tilingData->cols = D;
        tilingData->topk = topk;
        const uint32_t rowSplit = CeilDivU32(M, coreNum);
        const uint32_t maxIdxPerLoad = 34 * 1024 / sizeof(int32_t);
        const uint32_t alignUnit = topk * 8;
        uint32_t idxChunkSize = (rowSplit < maxIdxPerLoad) ? rowSplit : maxIdxPerLoad;
        idxChunkSize = (idxChunkSize / alignUnit) * alignUnit;
        if (idxChunkSize == 0) {
            idxChunkSize = alignUnit;
        }
        tilingData->idxChunkSize = idxChunkSize;

        // 执行 Kernel
        ICPU_SET_TILING_KEY(tilingKey);
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(mlp_gather_backward, coreNum, gradyGM, idxGM, gradxGM, workspace, tiling);

        // 比对结果
        for (size_t i = 0; i < static_cast<size_t>(outRows) * D; ++i) {
            EXPECT_EQ(memcmp(gradxGM + i * elemBytes, gradxGolden.data() + i * elemBytes, elemBytes), 0)
                << "gradx index: " << i;
        }

        AscendC::GmFree(tiling);
        AscendC::GmFree(workspace);
        AscendC::GmFree(gradxGM);
        AscendC::GmFree(idxGM);
        AscendC::GmFree(gradyGM);
    }
};

// bf16，topk=1，多核（no reduce 路径）
TEST_F(mlp_gather_backward_test, mlp_gather_backward_bf16_topk1)
{
    MlpGatherBackwardTestParams params = {.totalRows = 16, .cols = 32, .topk = 1, .dtype = 1};
    RunTest(params, 0, 4);
}

// fp16，topk=1，单核，列维度非 32B 对齐（cols=30）
TEST_F(mlp_gather_backward_test, mlp_gather_backward_fp16_topk1_unaligned)
{
    MlpGatherBackwardTestParams params = {.totalRows = 16, .cols = 30, .topk = 1, .dtype = 0};
    RunTest(params, 1, 1);
}

// bf16，topk=2，多核（reduce 路径，偶数 topk 走尾巴分支）
TEST_F(mlp_gather_backward_test, mlp_gather_backward_bf16_topk2)
{
    MlpGatherBackwardTestParams params = {.totalRows = 16, .cols = 32, .topk = 2, .dtype = 1};
    RunTest(params, 0, 2);
}

// fp16，topk=3，多核（reduce 路径，奇数 topk 走成对合并分支）
TEST_F(mlp_gather_backward_test, mlp_gather_backward_fp16_topk3)
{
    MlpGatherBackwardTestParams params = {.totalRows = 12, .cols = 16, .topk = 3, .dtype = 0};
    RunTest(params, 1, 2);
}

// fp32，topk=1，多核
TEST_F(mlp_gather_backward_test, mlp_gather_backward_fp32_topk1)
{
    MlpGatherBackwardTestParams params = {.totalRows = 16, .cols = 32, .topk = 1, .dtype = 2};
    RunTest(params, 2, 4);
}
