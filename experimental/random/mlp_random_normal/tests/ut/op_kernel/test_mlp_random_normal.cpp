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
 * \file test_mlp_random_normal.cpp
 * \brief MlpRandomNormal kernel UT（x86 CPU 仿真）
 */

#include <unistd.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <numeric>
#include <vector>
#include <iostream>

#include "gtest/gtest.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "mlp_random_normal_tiling_def.h"
#endif

using namespace std;

extern "C" __global__ __aicore__ void mlp_random_normal(GM_ADDR self, GM_ADDR self_ref, GM_ADDR workspace,
                                                        GM_ADDR tiling);

namespace {
constexpr uint32_t BLOCK_SIZE = 256;
constexpr uint32_t BATCH_NUM_PER_HANDLE = 6;
constexpr int64_t SINGLE_THREAD_N = 132 * 2048;

enum class DType { FP32, FP16, BF16 };

// IEEE 754 float -> fp16 位模式转换（round to nearest even）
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

// IEEE 754 float -> bf16 位模式转换（截断高 16 位，测试数据为精确可表示值，无精度损失）
uint16_t FloatToBf16Bits(float value)
{
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

float Fp16BitsToFloat(uint16_t bits)
{
    uint32_t sign = static_cast<uint32_t>(bits & 0x8000) << 16;
    uint32_t exp = (bits >> 10) & 0x1F;
    uint32_t mantissa = bits & 0x3FF;
    uint32_t out = 0;
    if (exp == 0) {
        out = sign;
    } else if (exp == 31) {
        out = sign | 0x7F800000 | (mantissa << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (mantissa << 13);
    }
    float f = 0.0f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

float Bf16BitsToFloat(uint16_t bits)
{
    uint32_t out = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

uint32_t FloatToBits(float value)
{
    uint32_t bits = 0;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// 结构化测试参数
struct MlpRandomNormalTestParams {
    DType dtype;
    int64_t count;
    int coreNum;
    float mean;
    float stdVal;
};
} // namespace

class mlp_random_normal_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "mlp_random_normal_test SetUp\n" << endl; }
    static void TearDownTestCase() { cout << "mlp_random_normal_test TearDown\n" << endl; }

    // 按 host tiling 公式手动构造 tiling，blockDim 与 useCoreNum 一致。
    static MlpRandomNormalTilingData BuildTiling(const MlpRandomNormalTestParams& params, int64_t seed)
    {
        MlpRandomNormalTilingData tiling;
        const int64_t numel = params.count;
        const uint32_t batchNumTotal = static_cast<uint32_t>((numel + BLOCK_SIZE - 1) / BLOCK_SIZE);
        const uint32_t stepBlock = batchNumTotal;
        const uint32_t roundedSizeBlock = static_cast<uint32_t>(
            ((numel - 1) / (static_cast<int64_t>(BLOCK_SIZE) * batchNumTotal) + 1) * batchNumTotal);
        const uint32_t useCoreNum = static_cast<uint32_t>(params.coreNum);
        const uint32_t batchNumPerCore = (batchNumTotal + useCoreNum - 1) / useCoreNum;
        const uint32_t batchNumTailCore = batchNumTotal - (useCoreNum - 1) * batchNumPerCore;

        tiling.key0 = static_cast<uint32_t>(seed);
        tiling.key1 = static_cast<uint32_t>(seed >> 32);
        tiling.useCoreNum = useCoreNum;
        tiling.batchNumPerCore = batchNumPerCore;
        tiling.batchNumTailCore = batchNumTailCore;
        tiling.batchNumTotal = batchNumTotal;
        tiling.numel = numel;
        tiling.stepBlock = stepBlock;
        tiling.roundedSizeBlock = roundedSizeBlock;
        tiling.handleNumLoop = batchNumPerCore / BATCH_NUM_PER_HANDLE;
        tiling.handleNumTail = batchNumPerCore - tiling.handleNumLoop * BATCH_NUM_PER_HANDLE;
        tiling.global_offset = 0;
        tiling.tensorDims = 1;
        tiling.single_thread_n = static_cast<uint64_t>(SINGLE_THREAD_N);
        tiling.offset_gen = 0;
        tiling.mean = params.mean;
        tiling.std_val = params.stdVal;
        tiling.global_shape[0] = static_cast<uint64_t>(numel);
        tiling.local_shape[0] = static_cast<uint64_t>(numel);
        tiling.local_offset[0] = 0;
        tiling.global_strides[0] = 1;
        return tiling;
    }

    static int TilingKeyFor(DType dtype)
    {
        switch (dtype) {
            case DType::FP32:
                return 3;
            case DType::FP16:
                return 1;
            case DType::BF16:
                return 2;
        }
        return 0;
    }

    static size_t ElemBytes(DType dtype) { return dtype == DType::FP32 ? sizeof(float) : sizeof(uint16_t); }

    // 运行一次 kernel（原地：self 与 self_ref 同一指针）。
    static void RunKernel(const MlpRandomNormalTestParams& params, uint8_t* selfGM, uint8_t* workspace, uint8_t* tiling)
    {
        int tilingKey = TilingKeyFor(params.dtype);
        ICPU_SET_TILING_KEY(tilingKey);
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(mlp_random_normal, params.coreNum, selfGM, selfGM, workspace, tiling);
    }
};

// tilingKey 3: fp32，mean=2.0 / std=0 → 输出恒等于 mean（确定性、可精确校验）
TEST_F(mlp_random_normal_test, mlp_random_normal_kernel_test_fp32_std0)
{
    MlpRandomNormalTestParams params = {DType::FP32, 512, 1, 2.0f, 0.0f};
    const size_t elemBytes = ElemBytes(params.dtype);
    const size_t selfSize = static_cast<size_t>(params.count) * elemBytes;

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(MlpRandomNormalTilingData));
    uint8_t* selfGM = (uint8_t*)AscendC::GmAlloc(selfSize);
    memset(selfGM, 0, selfSize);

    MlpRandomNormalTilingData tilingData = BuildTiling(params, 42);
    memcpy(tiling, &tilingData, sizeof(tilingData));

    RunKernel(params, selfGM, workspace, tiling);

    const uint32_t expected = FloatToBits(params.mean);
    for (int64_t i = 0; i < params.count; ++i) {
        uint32_t got = 0;
        memcpy(&got, selfGM + static_cast<size_t>(i) * elemBytes, sizeof(uint32_t));
        EXPECT_EQ(got, expected) << "index: " << i;
    }

    AscendC::GmFree(selfGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// tilingKey 1: fp16，count=1000 非对齐 + 4 核（尾核走 DataCopyPad 分支）
TEST_F(mlp_random_normal_test, mlp_random_normal_kernel_test_fp16_std0_tail)
{
    MlpRandomNormalTestParams params = {DType::FP16, 1000, 4, -1.5f, 0.0f};
    const size_t elemBytes = ElemBytes(params.dtype);
    const size_t selfSize = static_cast<size_t>(params.count) * elemBytes;

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(MlpRandomNormalTilingData));
    uint8_t* selfGM = (uint8_t*)AscendC::GmAlloc(selfSize);
    memset(selfGM, 0, selfSize);

    MlpRandomNormalTilingData tilingData = BuildTiling(params, 123);
    memcpy(tiling, &tilingData, sizeof(tilingData));

    RunKernel(params, selfGM, workspace, tiling);

    const uint16_t expected = FloatToFp16Bits(params.mean);
    for (int64_t i = 0; i < params.count; ++i) {
        uint16_t got = 0;
        memcpy(&got, selfGM + static_cast<size_t>(i) * elemBytes, sizeof(uint16_t));
        EXPECT_EQ(got, expected) << "index: " << i;
    }

    AscendC::GmFree(selfGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// tilingKey 2: bf16，count=1536（多 handle 循环 handleNumLoop>0），单核
TEST_F(mlp_random_normal_test, mlp_random_normal_kernel_test_bf16_std0)
{
    MlpRandomNormalTestParams params = {DType::BF16, 1536, 1, 3.0f, 0.0f};
    const size_t elemBytes = ElemBytes(params.dtype);
    const size_t selfSize = static_cast<size_t>(params.count) * elemBytes;

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(MlpRandomNormalTilingData));
    uint8_t* selfGM = (uint8_t*)AscendC::GmAlloc(selfSize);
    memset(selfGM, 0, selfSize);

    MlpRandomNormalTilingData tilingData = BuildTiling(params, 7);
    memcpy(tiling, &tilingData, sizeof(tilingData));

    RunKernel(params, selfGM, workspace, tiling);

    const uint16_t expected = FloatToBf16Bits(params.mean);
    for (int64_t i = 0; i < params.count; ++i) {
        uint16_t got = 0;
        memcpy(&got, selfGM + static_cast<size_t>(i) * elemBytes, sizeof(uint16_t));
        EXPECT_EQ(got, expected) << "index: " << i;
    }

    AscendC::GmFree(selfGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

// tilingKey 3: fp32，std=1 统计校验（有限值、均值/方差接近 N(0,1)、且存在取值差异）
TEST_F(mlp_random_normal_test, mlp_random_normal_kernel_test_fp32_standard_normal)
{
    MlpRandomNormalTestParams params = {DType::FP32, 4096, 1, 0.0f, 1.0f};
    const size_t elemBytes = ElemBytes(params.dtype);
    const size_t selfSize = static_cast<size_t>(params.count) * elemBytes;

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(MlpRandomNormalTilingData));
    uint8_t* selfGM = (uint8_t*)AscendC::GmAlloc(selfSize);
    memset(selfGM, 0, selfSize);

    MlpRandomNormalTilingData tilingData = BuildTiling(params, 2024);
    memcpy(tiling, &tilingData, sizeof(tilingData));

    RunKernel(params, selfGM, workspace, tiling);

    vector<float> out(static_cast<size_t>(params.count), 0.0f);
    memcpy(out.data(), selfGM, selfSize);
    double sum = 0.0;
    double sumSq = 0.0;
    bool allFinite = true;
    bool hasVariation = false;
    for (int64_t i = 0; i < params.count; ++i) {
        float v = out[static_cast<size_t>(i)];
        allFinite = allFinite && std::isfinite(v);
        sum += v;
        sumSq += static_cast<double>(v) * static_cast<double>(v);
        if (i > 0 && v != out[0]) {
            hasVariation = true;
        }
    }
    double mean = sum / static_cast<double>(params.count);
    double var = sumSq / static_cast<double>(params.count) - mean * mean;
    EXPECT_TRUE(allFinite);
    EXPECT_TRUE(hasVariation);
    EXPECT_NEAR(mean, 0.0, 0.1);
    EXPECT_NEAR(var, 1.0, 0.15);

    AscendC::GmFree(selfGM);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}
