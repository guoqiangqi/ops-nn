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
 * \file test_anti_mx_quant.cpp
 * \brief Kernel UT for AntiMxQuant operator.
 * \details Tests FP8_E4M3FN -> FP32 tail-axis dequantization path.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <cstring>
#include <cstdint>
#include <cmath>
#include "tikicpulib.h"
#include "../../../op_kernel/anti_mx_quant.cpp"

using namespace std;

extern "C" __global__ __aicore__ void anti_mx_quant(GM_ADDR x, GM_ADDR mxScale, GM_ADDR y, GM_ADDR workspace,
                                                    GM_ADDR tiling);

namespace {
// e4m3fn 位级解码（IEEE 精确；0x7F/0xFF 为 NaN，测试数据中排除）
float DecodeE4M3Fn(uint8_t b)
{
    const uint32_t sign = (b >> 7) & 0x1u;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    float val;
    if (exp == 0) {
        val = (mant == 0) ? 0.0f : static_cast<float>(mant) * 0.001953125f; // mant * 2^-9
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

// E8M0 解码：2^(raw-127)，raw 取 117..133（2^-10..2^6，fp32 精确）
float DecodeE8M0(uint8_t raw) { return std::ldexp(1.0f, static_cast<int>(raw) - 127); }

// 已知值输入：x 扫描代表性 e4m3fn 位模式（排除 NaN 编码）
void FillKnownInputs(uint8_t* x, uint8_t* mxScale, int64_t rowNum, int64_t scaleColNum)
{
    const uint8_t validPattern[] = {0x00, 0x01, 0x02, 0x03, 0x11, 0x2A, 0x3C, 0x55, 0x7E, 0x80, 0x81, 0x93, 0xB8,
                                    0xC7, 0xD0, 0xE5, 0xF6, 0xFC, 0xFE, 0x18, 0x27, 0x36, 0x44, 0x52, 0x66, 0x7A,
                                    0x8C, 0x9F, 0xAB, 0xBD, 0xCE, 0xDD, 0xEB, 0xF9, 0x07, 0x0F, 0x1F, 0x2F, 0x3F,
                                    0x4F, 0x5F, 0x6F, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xEE, 0x14, 0x2E, 0x42};
    const int64_t patternNum = sizeof(validPattern) / sizeof(validPattern[0]);
    for (int64_t i = 0; i < rowNum * scaleColNum * 32; i++) {
        x[i] = validPattern[i % patternNum];
    }
    for (int64_t r = 0; r < rowNum; r++) {
        for (int64_t g = 0; g < scaleColNum; g++) {
            mxScale[r * scaleColNum + g] = 117u + static_cast<uint8_t>((r * 3 + g) % 17);
        }
    }
}

// 逐元素位级校验：y[r*colNum+c] = e4m3fn(x[..]) * e8m0(mxScale[r*scaleColNum + c/32])
// 全部运算在 fp32 精确可表示（4 位尾数 × 2 的幂），位比对确定性成立。
void VerifyAntiMxQuantFp32(const uint8_t* x, const uint8_t* mxScale, const float* y, int64_t rowNum, int64_t colNum,
                           int64_t scaleColNum, const char* caseName)
{
    const uint8_t validPattern[] = {0x00, 0x01, 0x02, 0x03, 0x11, 0x2A, 0x3C, 0x55, 0x7E, 0x80, 0x81, 0x93, 0xB8,
                                    0xC7, 0xD0, 0xE5, 0xF6, 0xFC, 0xFE, 0x18, 0x27, 0x36, 0x44, 0x52, 0x66, 0x7A,
                                    0x8C, 0x9F, 0xAB, 0xBD, 0xCE, 0xDD, 0xEB, 0xF9, 0x07, 0x0F, 0x1F, 0x2F, 0x3F,
                                    0x4F, 0x5F, 0x6F, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xEE, 0x14, 0x2E, 0x42};
    const int64_t patternNum = sizeof(validPattern) / sizeof(validPattern[0]);
    uint32_t mismatch = 0;
    float maxAbsErr = 0.0f;
    for (int64_t r = 0; r < rowNum; r++) {
        for (int64_t c = 0; c < colNum; c++) {
            const int64_t idx = r * colNum + c;
            const uint8_t xByte = validPattern[idx % patternNum];
            ASSERT_EQ(x[idx], xByte) << caseName << " input x corrupted at (" << r << "," << c << ")";
            const int64_t group = c / 32;
            const uint8_t scaleRaw = 117u + static_cast<uint8_t>((r * 3 + group) % 17);
            ASSERT_EQ(mxScale[r * scaleColNum + group], scaleRaw) << caseName << " scale corrupted";
            const float expected = DecodeE4M3Fn(xByte) * DecodeE8M0(scaleRaw);
            const float err = std::fabs(y[idx] - expected);
            if (std::memcmp(&y[idx], &expected, sizeof(float)) != 0) {
                mismatch++;
                if (mismatch <= 3) {
                    cout << "[FAIL] " << caseName << " (" << r << "," << c << "): y=" << y[idx]
                         << " expected=" << expected << endl;
                }
            }
            if (err > maxAbsErr) {
                maxAbsErr = err;
            }
        }
    }
    cout << "[INFO] " << caseName << ": " << rowNum * colNum << " elems, mismatch=" << mismatch
         << ", maxAbsErr=" << maxAbsErr << endl;
    ASSERT_EQ(mismatch, 0u) << caseName << " has " << mismatch << " elements mismatch";
}
} // namespace

// Hardware / platform constants
constexpr size_t kUbSize = 253952;
constexpr size_t kWorkspaceSize = 1024ULL * 1024 * 16; // 16MB
constexpr uint32_t kDstTypeFp32 = 0;
constexpr uint32_t kTotalCoreNum = 64;
constexpr uint32_t kScaleBytesPerRow = 32;
constexpr uint32_t kVectorBlockSize = 512;
constexpr uint32_t kSingleCore = 1;
constexpr uint32_t kTwoCores = 2;
constexpr uint32_t kSingleTile = 1;
constexpr uint32_t kTilingKey0 = 0;

class anti_mx_quant_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "anti_mx_quant_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "anti_mx_quant_test TearDown\n" << endl; }
};

TEST_F(anti_mx_quant_test, fp8_e4m3_to_fp32_basic)
{
    // Shape: [rowNum, colNum], FP8 input -> FP32 output; scaleColNum = ceil(ceil(512/32)/2)*2 = 16
    constexpr int64_t kRowNum = 2;
    constexpr int64_t kColNum = 512;
    constexpr int64_t kScaleColNum16 = 16;
    constexpr int64_t kRowNormalBlockNum = kSingleCore;
    constexpr int64_t kColNormalBlockNum = kSingleCore;
    constexpr int64_t kColTailLen = kColNum;
    constexpr int64_t kRowTailLen = kRowNum;
    constexpr uint32_t kMaxUbBlockNum = 800;
    constexpr uint32_t kBlockDim = kSingleCore;

    size_t xSize = kRowNum * kColNum * sizeof(uint8_t);
    size_t scaleSize = kRowNum * kScaleBytesPerRow * sizeof(uint8_t);
    size_t ySize = kRowNum * kColNum * sizeof(float);
    size_t tilingSize = sizeof(AntiMxQuantTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(scaleSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    // Construct tiling data for [kRowNum, kColNum] shape, single core
    AntiMxQuantTilingData* tilingData = reinterpret_cast<AntiMxQuantTilingData*>(tiling);
    tilingData->ubSize = kUbSize;
    tilingData->dstType = kDstTypeFp32;
    tilingData->totalCoreNum = kTotalCoreNum;
    tilingData->usedCoreNum = kSingleCore;
    tilingData->rowTileNum = kSingleTile;
    tilingData->colTileNum = kSingleTile;
    tilingData->rowNum = kRowNum;
    tilingData->colNum = kColNum;
    tilingData->colNormalBlockNum = kColNormalBlockNum;
    tilingData->colTailLen = kColTailLen;
    tilingData->rowNormalBlockNum = kRowNormalBlockNum;
    tilingData->rowTailLen = kRowTailLen;
    tilingData->maxUbBlockNum = kMaxUbBlockNum;

    FillKnownInputs(x, mxScale, kRowNum, kScaleColNum16);
    memset(y, 0xA5, ySize);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(kTilingKey0);

    uint32_t blockDim = kBlockDim;
    auto kernel_func = [](GM_ADDR x, GM_ADDR mxScale, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::anti_mx_quant<kTilingKey0>(x, mxScale, y, workspace, tiling);
    };
    ICPU_RUN_KF(kernel_func, blockDim, x, mxScale, y, workspace, tiling);

    VerifyAntiMxQuantFp32(x, mxScale, reinterpret_cast<const float*>(y), kRowNum, kColNum, kScaleColNum16,
                          "fp8_e4m3_to_fp32_basic");

    AscendC::GmFree(x);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test with tail blocks: shape [3, 600] -> colNum=600, colTailLen=88 (600-kVectorBlockSize=88)
TEST_F(anti_mx_quant_test, fp8_e4m3_to_fp32_with_tail)
{
    // scaleColNum = ceil(ceil(600/32)/2)*2 = 20；双核列切分（512 正常块 + 88 尾块）。
    // 注：原用例 colTileNum=1/rowTailLen=0 的 tiling 不自洽（尾核仅覆盖 88 列、行循环退化为 0），
    // 修正为 colTileNum=2 + usedCoreNum=2 使 [3,600] 全量覆盖。
    constexpr int64_t kRowNum = 3;
    constexpr int64_t kColNum = 600;
    constexpr int64_t kScaleColNum20 = 20;
    constexpr int64_t kColNormalBlockNum = kSingleCore;
    constexpr int64_t kColTailLen = kColNum - kVectorBlockSize;
    constexpr int64_t kRowNormalBlockNum = kRowNum;
    constexpr int64_t kRowTailLen = kRowNum;
    constexpr uint32_t kMaxUbBlockNum = 2;
    constexpr uint32_t kBlockDim = kTwoCores;

    size_t xSize = kRowNum * kColNum * sizeof(uint8_t);
    size_t scaleSize = kRowNum * kScaleBytesPerRow * sizeof(uint8_t);
    size_t ySize = kRowNum * kColNum * sizeof(float);
    size_t tilingSize = sizeof(AntiMxQuantTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(scaleSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    AntiMxQuantTilingData* tilingData = reinterpret_cast<AntiMxQuantTilingData*>(tiling);
    tilingData->ubSize = kUbSize;
    tilingData->dstType = kDstTypeFp32;
    tilingData->totalCoreNum = kTwoCores;
    tilingData->usedCoreNum = kTwoCores;
    tilingData->rowTileNum = kSingleTile;
    tilingData->colTileNum = kTwoCores;
    tilingData->rowNum = kRowNum;
    tilingData->colNum = kColNum;
    tilingData->colNormalBlockNum = kColNormalBlockNum;
    tilingData->colTailLen = kColTailLen;
    tilingData->rowNormalBlockNum = kRowNormalBlockNum;
    tilingData->rowTailLen = kRowTailLen;
    tilingData->maxUbBlockNum = kMaxUbBlockNum;

    FillKnownInputs(x, mxScale, kRowNum, kScaleColNum20);
    memset(y, 0xA5, ySize);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(kTilingKey0);

    uint32_t blockDim = kBlockDim;
    auto kernel_func = [](GM_ADDR x, GM_ADDR mxScale, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::anti_mx_quant<kTilingKey0>(x, mxScale, y, workspace, tiling);
    };
    ICPU_RUN_KF(kernel_func, blockDim, x, mxScale, y, workspace, tiling);

    VerifyAntiMxQuantFp32(x, mxScale, reinterpret_cast<const float*>(y), kRowNum, kColNum, kScaleColNum20,
                          "fp8_e4m3_to_fp32_with_tail");

    AscendC::GmFree(x);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test multi-core: 2 cores, shape [4, 512]
TEST_F(anti_mx_quant_test, fp8_e4m3_to_fp32_multicore)
{
    // 双核行切分；scaleColNum = 16。
    // 注：原用例 colTailLen=0/rowTailLen=0 的 tiling 不自洽（列块数为 0 导致循环退化），
    // 修正为 colTailLen=512 + rowTailLen=2 使 [4,512] 全量覆盖。
    constexpr int64_t kRowNum = 4;
    constexpr int64_t kColNum = 512;
    constexpr int64_t kScaleColNum16 = 16;
    constexpr int64_t kRowNormalBlockNum = 2;
    constexpr uint32_t kUsedCoreNum = 2;
    constexpr int64_t kColNormalBlockNum = kSingleCore;
    constexpr int64_t kColTailLen = kColNum;
    constexpr int64_t kRowTailLen = 2;
    constexpr uint32_t kMaxUbBlockNum = 2;

    size_t xSize = kRowNum * kColNum * sizeof(uint8_t);
    size_t scaleSize = kRowNum * kScaleBytesPerRow * sizeof(uint8_t);
    size_t ySize = kRowNum * kColNum * sizeof(float);
    size_t tilingSize = sizeof(AntiMxQuantTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xSize);
    uint8_t* mxScale = (uint8_t*)AscendC::GmAlloc(scaleSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(ySize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(kWorkspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    AntiMxQuantTilingData* tilingData = reinterpret_cast<AntiMxQuantTilingData*>(tiling);
    tilingData->ubSize = kUbSize;
    tilingData->dstType = kDstTypeFp32;
    tilingData->totalCoreNum = kUsedCoreNum;
    tilingData->usedCoreNum = kUsedCoreNum;
    tilingData->rowTileNum = kUsedCoreNum;
    tilingData->colTileNum = kSingleTile;
    tilingData->rowNum = kRowNum;
    tilingData->colNum = kColNum;
    tilingData->colNormalBlockNum = kColNormalBlockNum;
    tilingData->colTailLen = kColTailLen;
    tilingData->rowNormalBlockNum = kRowNormalBlockNum;
    tilingData->rowTailLen = kRowTailLen;
    tilingData->maxUbBlockNum = kMaxUbBlockNum;

    FillKnownInputs(x, mxScale, kRowNum, kScaleColNum16);
    memset(y, 0xA5, ySize);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(kTilingKey0);

    uint32_t blockDim = kUsedCoreNum;
    auto kernel_func = [](GM_ADDR x, GM_ADDR mxScale, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::anti_mx_quant<kTilingKey0>(x, mxScale, y, workspace, tiling);
    };
    ICPU_RUN_KF(kernel_func, blockDim, x, mxScale, y, workspace, tiling);

    VerifyAntiMxQuantFp32(x, mxScale, reinterpret_cast<const float*>(y), kRowNum, kColNum, kScaleColNum16,
                          "fp8_e4m3_to_fp32_multicore");

    AscendC::GmFree(x);
    AscendC::GmFree(mxScale);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
