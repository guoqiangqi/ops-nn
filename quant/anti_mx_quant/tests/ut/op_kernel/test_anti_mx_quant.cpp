/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <type_traits>
#include <vector>
#include <gtest/gtest.h>

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include <cstdint>
#include <cmath>
#include <limits>

#include "../../../op_kernel/anti_mx_quant.cpp"

using namespace std;

namespace {
constexpr size_t kUbSize = 253952;
constexpr uint32_t kDstTypeFp32 = 0;
constexpr uint32_t kTotalCoreNum = 64;
constexpr uint32_t kTilingKeyTailAxis = 0; // TPL_AXIS_TAIL + TPL_SCALE_E8M0
constexpr uint32_t kTilingKeyTailAxisNvfp4 = 2; // TPL_AXIS_TAIL + (TPL_SCALE_E4M3 << 1)
constexpr int64_t kBlockSize = 32;         // mx group 大小：每 32 个元素共享 1 字节 E8M0 scale
constexpr int64_t kSplitM = 1;             // 宿侧 tiling：行方向块大小
constexpr int64_t kSplitN = 512;           // 宿侧 tiling：列方向块大小
constexpr int64_t kBlocksPer512 = 16;      // 512 / 32
// FP8 -> FP32 每个 512 元素块占用：DB_BUFFER * (512 + 2048 + 16) + 64 = 5216 字节
constexpr int64_t kBytesPerUbBlock = 2 * (512 + 2048 + 16) + 64;

static inline int64_t CeilDivInt(int64_t a, int64_t b) { return (a + b - 1) / b; }

// FP8_E4M3FN 解码：S|EEEE|MMM，bias 7，无 inf，S.1111.111 = NaN
static inline float Fp8E4m3fnToFloat(uint8_t v)
{
    const uint32_t sign = (v >> 7) & 0x1U;
    const uint32_t exp = (v >> 3) & 0xFU;
    const uint32_t man = v & 0x7U;
    float val = 0.0f;
    if (exp == 0) {
        val = std::ldexp(static_cast<float>(man), -9); // 次正规数：(m / 8) * 2^-6
    } else if (exp == 0xFU && man == 0x7U) {
        return std::numeric_limits<float>::quiet_NaN(); // 0x7F / 0xFF
    } else {
        val = std::ldexp(static_cast<float>(8 + man), static_cast<int>(exp) - 10); // (1 + m/8) * 2^(e-7)
    }
    return sign ? -val : val;
}

// FP8_E8M0 解码：value = 2^(code - 127)。测试取值范围保证 E8M0 -> BF16 -> FP32 链路精确可表示
static inline float E8m0ScaleToFloat(uint8_t v) { return std::ldexp(1.0f, static_cast<int>(v) - 127); }

// 测试专用入口：UT 的 CMake 只固化一组 DTYPE_X/DTYPE_Y，这里按需直接实例化
// (T, U, scaleMode)，同一用例集即可覆盖 FP8/FP4 与 E8M0/E4M3 组合。
template <typename T, typename U, uint64_t scaleMode>
__global__ __aicore__ void AntiMxQuantTestKernel(GM_ADDR x, GM_ADDR mxScale, GM_ADDR y, GM_ADDR workspace,
                                                 GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(AntiMxQuantTilingData);
    GET_TILING_DATA_WITH_STRUCT(AntiMxQuantTilingData, tilingData, tiling);
    AntiMxQuantTailAxis<T, U, scaleMode> op;
    op.Init(x, mxScale, y, &tilingData);
    op.Process();
}
} // namespace

class anti_mx_quant_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "anti_mx_quant_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "anti_mx_quant_test TearDown\n" << endl; }
};

// 公共执行函数：构造已知值数据 -> 调 kernel -> 逐元素位级校验
static void RunAntiMxQuantCase(int64_t rowNum, int64_t colNum, int64_t rowTileNum, int64_t colTileNum)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    // mxScale 每行布局：ceil2(ceil(colNum / 32)) 字节 E8M0
    const int64_t scaleColNum = CeilDivInt(CeilDivInt(colNum, kBlockSize), 2) * 2;
    size_t shape_x = rowNum * colNum * sizeof(uint8_t);
    size_t shape_mxScale = rowNum * scaleColNum * sizeof(uint8_t);
    size_t shape_y = rowNum * colNum * sizeof(float);

    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(AntiMxQuantTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);

    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(shape_x);
    uint8_t* mxScaleGM = (uint8_t*)AscendC::GmAlloc(shape_mxScale);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(shape_y);

    memset(xGM, 0, shape_x);
    memset(mxScaleGM, 0, shape_mxScale);
    memset(yGM, 0, shape_y);

    // 已知值输入：x[i] = (i * 67 + 29) & 0xFF 覆盖全部 256 个 E4M3FN 编码（正常数/次正规数/±0/NaN）；
    // mxScale[r][g] = 127 + ((r + g) % 5) - 2，指数 125~129（即 2^-2 ~ 2^2），相邻 group 的 scale
    {
        for (int64_t i = 0; i < rowNum * colNum; i++) {
            xGM[i] = static_cast<uint8_t>((i * 67 + 29) & 0xFF);
        }
        for (int64_t r = 0; r < rowNum; r++) {
            for (int64_t g = 0; g < scaleColNum; g++) {
                mxScaleGM[r * scaleColNum + g] = static_cast<uint8_t>(127 + ((r + g) % 5) - 2);
            }
        }
    }

    const int64_t rowBlockLoopNum = CeilDivInt(rowNum, kSplitM);
    const int64_t colBlockLoopNum = CeilDivInt(colNum, kSplitN);
    const int64_t usedCoreNum = rowTileNum * colTileNum;
    const int64_t rowNormalBlockNum = CeilDivInt(rowBlockLoopNum, rowTileNum);
    const int64_t colNormalBlockNum = CeilDivInt(colBlockLoopNum, colTileNum);
    const int64_t rowTailLen = rowNum - rowNormalBlockNum * (rowTileNum - 1);
    const int64_t colTailLen = colNum - colNormalBlockNum * kSplitN * (colTileNum - 1);
    ASSERT_GT(rowNormalBlockNum, 0);
    ASSERT_GT(colNormalBlockNum, 0);
    ASSERT_GT(rowTailLen, 0);
    ASSERT_GT(colTailLen, 0);
    ASSERT_EQ(rowNormalBlockNum * (rowTileNum - 1) + rowTailLen, rowNum);
    ASSERT_EQ(colNormalBlockNum * kSplitN * (colTileNum - 1) + colTailLen, colNum);

    AntiMxQuantTilingData* tilingData = reinterpret_cast<AntiMxQuantTilingData*>(tiling);
    tilingData->ubSize = kUbSize;
    tilingData->dstType = kDstTypeFp32;
    tilingData->totalCoreNum = kTotalCoreNum;
    tilingData->usedCoreNum = usedCoreNum;
    tilingData->rowTileNum = rowTileNum;
    tilingData->colTileNum = colTileNum;
    tilingData->rowNum = rowNum;
    tilingData->colNum = colNum;
    tilingData->colNormalBlockNum = colNormalBlockNum;
    tilingData->colTailLen = colTailLen;
    tilingData->rowNormalBlockNum = rowNormalBlockNum;
    tilingData->rowTailLen = rowTailLen;
    tilingData->maxUbBlockNum = (static_cast<int64_t>(kUbSize) / kBytesPerUbBlock) * kBlocksPer512;

    ICPU_SET_TILING_KEY(kTilingKeyTailAxis);
    ICPU_RUN_KF((AntiMxQuantTestKernel<fp8_e4m3fn_t, float, 0>), static_cast<uint32_t>(usedCoreNum), xGM, mxScaleGM, yGM, workspace,
                (uint8_t*)(tilingData));

    // 逐元素校验：y[r][c] = fp32(e4m3fn(x[r][c])) * 2^(E8M0(mxScale[r][c/32]) - 127)，位级一致
    {
        const float* yF = reinterpret_cast<const float*>(yGM);
        size_t n = shape_y / sizeof(float);
        for (size_t i = 0; i < n; i++) {
            int64_t r = static_cast<int64_t>(i) / colNum;
            int64_t c = static_cast<int64_t>(i) % colNum;
            float expected = Fp8E4m3fnToFloat(xGM[i]) * E8m0ScaleToFloat(mxScaleGM[r * scaleColNum + c / kBlockSize]);
            // NaN 传播语义：双方均为 NaN 视为一致
            bool nanMatch = std::isnan(expected) && std::isnan(yF[i]);
            if (!nanMatch && memcmp(&yF[i], &expected, sizeof(float)) != 0) {
                uint32_t expectedBits = 0;
                uint32_t actualBits = 0;
                (void)memcpy(&expectedBits, &expected, sizeof(expectedBits));
                (void)memcpy(&actualBits, &yF[i], sizeof(actualBits));
                printf("anti_mx_quant mismatch at [%ld, %ld]: xCode=0x%02X, scaleCode=0x%02X, "
                       "expected %f(0x%08X), got %f(0x%08X)\n",
                       static_cast<long>(r), static_cast<long>(c), static_cast<unsigned int>(xGM[i]),
                       static_cast<unsigned int>(mxScaleGM[r * scaleColNum + c / kBlockSize]), expected, expectedBits,
                       yF[i], actualBits);
                ASSERT_EQ(yF[i], expected);
                break;
            }
        }
    }
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    AscendC::GmFree((void*)xGM);
    AscendC::GmFree((void*)mxScaleGM);
    AscendC::GmFree((void*)yGM);
}

// 单核场景：shape [2, 512]，单个 1x512 列块，全部行落在核 0 上
TEST_F(anti_mx_quant_test, fp8_e4m3_to_fp32_basic) { RunAntiMxQuantCase(2, 512, 1, 1); }

// 列切分尾块场景：shape [3, 600] 双核，colTileNum=2 -> 核 0 处理 512 正常列，
// 核 1 处理 88 尾列；rowTailLen=3 保证行循环非退化
TEST_F(anti_mx_quant_test, fp8_e4m3_to_fp32_col_tail_multicore) { RunAntiMxQuantCase(3, 600, 1, 2); }

// 行切分多核场景：shape [4, 512] 双核，rowTileNum=2 -> 每核 2 行（2 + 2）；
// colTailLen=512（整块）保证列循环非退化
TEST_F(anti_mx_quant_test, fp8_e4m3_to_fp32_row_split_multicore) { RunAntiMxQuantCase(4, 512, 2, 1); }

// NVFP4（E2M1 x + E4M3FN mxscale，block16）逐比特校验。
// 输出为 FP32 或 BF16：E2M1（<=2 位有效位）× E4M3FN（<=4 位有效位）的乘积在 BF16 中精确，
// 因此 BF16 输出路径也要求位级一致。
template <typename OutT>
static void RunAntiMxQuantNvfp4Case(int64_t rowNum, int64_t colNum, int64_t rowTileNum, int64_t colTileNum)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    constexpr int64_t kNvBlockSize = 16;
    constexpr int64_t kNvBlocksPer512 = 32;
    constexpr bool kOutBf16 = std::is_same<OutT, bfloat16_t>::value;
    const int64_t scaleColNum = CeilDivInt(CeilDivInt(colNum, kNvBlockSize), 2) * 2;
    size_t shape_x = rowNum * colNum / 2;
    size_t shape_mxScale = rowNum * scaleColNum * sizeof(uint8_t);
    size_t shape_y = rowNum * colNum * sizeof(OutT);

    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(sysWorkspaceSize);
    size_t tilingSize = sizeof(AntiMxQuantTilingData);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingSize);
    uint8_t* xGM = (uint8_t*)AscendC::GmAlloc(shape_x);
    uint8_t* mxScaleGM = (uint8_t*)AscendC::GmAlloc(shape_mxScale);
    uint8_t* yGM = (uint8_t*)AscendC::GmAlloc(shape_y);
    memset(xGM, 0, shape_x);
    memset(mxScaleGM, 0, shape_mxScale);
    memset(yGM, 0, shape_y);

    const int64_t elemNum = rowNum * colNum;
    for (int64_t i = 0; i < elemNum; i += 2) {
        uint8_t lo = static_cast<uint8_t>((i * 5 + 1) & 0x0F) & 0x0F;
        uint8_t hi = static_cast<uint8_t>((i * 7 + 3) & 0x0F) & 0x0F;
        xGM[i / 2] = static_cast<uint8_t>(lo | (hi << 4));
    }
    // 覆盖 E4M3FN 的正常数/次正规数/零；偶对齐 pad 位置填 0
    for (int64_t r = 0; r < rowNum; r++) {
        for (int64_t g = 0; g < scaleColNum; g++) {
            // 1..126: 排除 0（零 scale 的 ±0 符号无契约）与 127（NaN）
            uint8_t code = static_cast<uint8_t>((r * 13 + g * 17) % 126 + 1);
            mxScaleGM[r * scaleColNum + g] = code;
        }
    }

    const int64_t rowBlockLoopNum = CeilDivInt(rowNum, kSplitM);
    const int64_t colBlockLoopNum = CeilDivInt(colNum, kSplitN);
    const int64_t usedCoreNum = rowTileNum * colTileNum;
    const int64_t rowNormalBlockNum = CeilDivInt(rowBlockLoopNum, rowTileNum);
    const int64_t colNormalBlockNum = CeilDivInt(colBlockLoopNum, colTileNum);
    const int64_t rowTailLen = rowNum - rowNormalBlockNum * (rowTileNum - 1);
    const int64_t colTailLen = colNum - colNormalBlockNum * kSplitN * (colTileNum - 1);
    ASSERT_GT(rowNormalBlockNum, 0);
    ASSERT_GT(colNormalBlockNum, 0);
    ASSERT_GT(rowTailLen, 0);
    ASSERT_GT(colTailLen, 0);

    AntiMxQuantTilingData* tilingData = reinterpret_cast<AntiMxQuantTilingData*>(tiling);
    tilingData->ubSize = kUbSize;
    tilingData->dstType = kOutBf16 ? 27 : 0;
    tilingData->totalCoreNum = kTotalCoreNum;
    tilingData->usedCoreNum = usedCoreNum;
    tilingData->rowTileNum = rowTileNum;
    tilingData->colTileNum = colTileNum;
    tilingData->rowNum = rowNum;
    tilingData->colNum = colNum;
    tilingData->colNormalBlockNum = colNormalBlockNum;
    tilingData->colTailLen = colTailLen;
    tilingData->rowNormalBlockNum = rowNormalBlockNum;
    tilingData->rowTailLen = rowTailLen;
    // 512 blocks per UB round keeps the CPU-sim UB pool within its limit while
    // still exercising multi-iteration column loops.
    constexpr int64_t kNvTestMaxUbBlocks = 512;
    tilingData->maxUbBlockNum = kNvTestMaxUbBlocks;

    ICPU_SET_TILING_KEY(kTilingKeyTailAxisNvfp4);
    ICPU_RUN_KF((AntiMxQuantTestKernel<fp4x2_e2m1_t, OutT, 1>), static_cast<uint32_t>(usedCoreNum), xGM, mxScaleGM, yGM, workspace,
                (uint8_t*)(tilingData));

    {
        for (size_t i = 0; i < static_cast<size_t>(elemNum); i++) {
            int64_t r = static_cast<int64_t>(i) / colNum;
            int64_t c = static_cast<int64_t>(i) % colNum;
            uint8_t packed = xGM[i / 2];
            uint8_t code = (i % 2 == 0) ? static_cast<uint8_t>(packed & 0x0F) :
                                          static_cast<uint8_t>((packed >> 4) & 0x0F);
            int64_t mag = code & 0x07;
            static constexpr float kE2M1Values[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
            float fp4 = kE2M1Values[mag];
            if ((code & 0x08) != 0) {
                fp4 = -fp4;
            }
            float expected = fp4 * Fp8E4m3fnToFloat(mxScaleGM[r * scaleColNum + c / kNvBlockSize]);
            if (kOutBf16) {
                uint32_t fbits = 0;
                (void)memcpy(&fbits, &expected, sizeof(fbits));
                uint16_t expectedBits = static_cast<uint16_t>(fbits >> 16);
                uint16_t actualBits = reinterpret_cast<const uint16_t*>(yGM)[i];
                if (actualBits != expectedBits) {
                    printf("nvfp4 bf16 mismatch at [%ld, %ld]: fp4=%f scale=0x%02X expected=0x%04X got=0x%04X\n",
                           static_cast<long>(r), static_cast<long>(c), fp4,
                           static_cast<unsigned int>(mxScaleGM[r * scaleColNum + c / kNvBlockSize]),
                           static_cast<unsigned int>(expectedBits), static_cast<unsigned int>(actualBits));
                    ASSERT_EQ(actualBits, expectedBits);
                    break;
                }
            } else {
                float actual = reinterpret_cast<const float*>(yGM)[i];
                if (memcmp(&actual, &expected, sizeof(float)) != 0) {
                    printf("nvfp4 fp32 mismatch at [%ld, %ld]: fp4=%f scale=0x%02X expected=%f got=%f\n",
                           static_cast<long>(r), static_cast<long>(c), fp4,
                           static_cast<unsigned int>(mxScaleGM[r * scaleColNum + c / kNvBlockSize]), expected, actual);
                    ASSERT_EQ(actual, expected);
                    break;
                }
            }
        }
    }
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    AscendC::GmFree((void*)xGM);
    AscendC::GmFree((void*)mxScaleGM);
    AscendC::GmFree((void*)yGM);
}

TEST_F(anti_mx_quant_test, nvfp4_e2m1_e4m3scale_to_fp32_basic) { RunAntiMxQuantNvfp4Case<float>(2, 512, 1, 1); }
TEST_F(anti_mx_quant_test, nvfp4_e2m1_e4m3scale_to_bf16_basic) { RunAntiMxQuantNvfp4Case<bfloat16_t>(2, 512, 1, 1); }
TEST_F(anti_mx_quant_test, nvfp4_e2m1_e4m3scale_to_fp32_col_tail) { RunAntiMxQuantNvfp4Case<float>(3, 600, 1, 2); }
TEST_F(anti_mx_quant_test, nvfp4_e2m1_e4m3scale_to_fp32_row_split) { RunAntiMxQuantNvfp4Case<float>(4, 512, 2, 1); }
