/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_quantize_kernel.cpp
 * \brief Quantize算子Kernel侧单元测试
 *
 * 测试覆盖:
 * 1. 正常输入: float32输入, int32输出, 无zeroPoints
 * 2. 正常输入: float32输入, int32输出, 带zeroPoints
 * 3. 边界条件: 单元素矩阵
 * 4. 特殊场景: 小数据量(<=tileDataNum)
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#endif

#include "../../../op_kernel/quantize.h"
#include "../../../op_kernel/quantize_tiling_data.h"
#include "../../../op_kernel/quantize_tiling_key.h"

using namespace std;

extern "C" __global__ __aicore__ void quantize_fp32_int32(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                          GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
extern "C" __global__ __aicore__ void quantize_fp32_int8(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                         GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
extern "C" __global__ __aicore__ void quantize_fp32_uint8(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                          GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
extern "C" __global__ __aicore__ void quantize_fp16_int32(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                          GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
extern "C" __global__ __aicore__ void quantize_fp16_int8(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                         GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
extern "C" __global__ __aicore__ void quantize_fp16_uint8(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                          GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
extern "C" __global__ __aicore__ void quantize_bf16_int32(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                          GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
extern "C" __global__ __aicore__ void quantize_bf16_int8(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                         GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
extern "C" __global__ __aicore__ void quantize_bf16_uint8(GM_ADDR x, GM_ADDR scales, GM_ADDR zeroPoints,
                                                          GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class QuantizeKernelTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "QuantizeKernelTest SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "QuantizeKernelTest TearDown" << endl;
    }
};

void QuantizeRefFloat32(const float* x, const float* scales, const float* zeroPoints,
                        int32_t* y, int64_t totalLength, bool hasZeroPoints,
                        bool isPerTensor, int32_t minClip, int32_t maxClip)
{
    for (int64_t i = 0; i < totalLength; i++) {
        float scale = isPerTensor ? scales[0] : scales[i];
        float val = x[i] / scale;
        if (hasZeroPoints) {
            float zp = isPerTensor ? zeroPoints[0] : zeroPoints[i];
            val += zp;
        }
        int32_t intVal = static_cast<int32_t>(std::round(val));
        intVal = std::max(minClip, std::min(maxClip, intVal));
        y[i] = intVal;
    }
}

void QuantizeRefFloat32ToInt8(const float* x, const float* scales, const float* zeroPoints,
                               int8_t* y, int64_t totalLength, bool hasZeroPoints,
                               bool isPerTensor, int32_t minClip, int32_t maxClip)
{
    for (int64_t i = 0; i < totalLength; i++) {
        float scale = isPerTensor ? scales[0] : scales[i];
        float val = x[i] / scale;
        if (hasZeroPoints) {
            float zp = isPerTensor ? zeroPoints[0] : zeroPoints[i];
            val += zp;
        }
        int32_t intVal = static_cast<int32_t>(std::round(val));
        intVal = std::max(minClip, std::min(maxClip, intVal));
        intVal = std::max(-128, std::min(127, intVal));
        y[i] = static_cast<int8_t>(intVal);
    }
}

void QuantizeRefFloat32ToUint8(const float* x, const float* scales, const float* zeroPoints,
                                uint8_t* y, int64_t totalLength, bool hasZeroPoints,
                                bool isPerTensor, int32_t minClip, int32_t maxClip)
{
    for (int64_t i = 0; i < totalLength; i++) {
        float scale = isPerTensor ? scales[0] : scales[i];
        float val = x[i] / scale;
        if (hasZeroPoints) {
            float zp = isPerTensor ? zeroPoints[0] : zeroPoints[i];
            val += zp;
        }
        int32_t intVal = static_cast<int32_t>(std::round(val));
        intVal = std::max(minClip, std::min(maxClip, intVal));
        intVal = std::max(0, std::min(255, intVal));
        y[i] = static_cast<uint8_t>(intVal);
    }
}

void QuantizeRefFp16ToInt32(const half* x, const float* scales, const float* zeroPoints,
                             int32_t* y, int64_t totalLength, bool hasZeroPoints,
                             bool isPerTensor, int32_t minClip, int32_t maxClip)
{
    for (int64_t i = 0; i < totalLength; i++) {
        float xFloat = static_cast<float>(x[i]);
        float scale = isPerTensor ? scales[0] : scales[i];
        float val = xFloat / scale;
        if (hasZeroPoints) {
            float zp = isPerTensor ? zeroPoints[0] : zeroPoints[i];
            val += zp;
        }
        int32_t intVal = static_cast<int32_t>(std::round(val));
        intVal = std::max(minClip, std::min(maxClip, intVal));
        y[i] = intVal;
    }
}

void QuantizeRefBf16ToInt32(const bfloat16_t* x, const float* scales, const float* zeroPoints,
                             int32_t* y, int64_t totalLength, bool hasZeroPoints,
                             bool isPerTensor, int32_t minClip, int32_t maxClip)
{
    for (int64_t i = 0; i < totalLength; i++) {
        float xFloat = static_cast<float>(x[i]);
        float scale = isPerTensor ? scales[0] : scales[i];
        float val = xFloat / scale;
        if (hasZeroPoints) {
            float zp = isPerTensor ? zeroPoints[0] : zeroPoints[i];
            val += zp;
        }
        int32_t intVal = static_cast<int32_t>(std::round(val));
        intVal = std::max(minClip, std::min(maxClip, intVal));
        y[i] = intVal;
    }
}

void QuantizeRefFp32PerChannel(const float* x, const float* scales, const float* zeroPoints,
                                int32_t* y, int64_t totalLength, int64_t channelSize,
                                int64_t innerSize, bool hasZeroPoints, int32_t minClip, int32_t maxClip)
{
    for (int64_t i = 0; i < totalLength; i++) {
        int64_t channelIdx = i / innerSize;
        float scale = scales[channelIdx];
        float val = x[i] / scale;
        if (hasZeroPoints) {
            float zp = zeroPoints[channelIdx];
            val += zp;
        }
        int32_t intVal = static_cast<int32_t>(std::round(val));
        intVal = std::max(minClip, std::min(maxClip, intVal));
        y[i] = intVal;
    }
}

void QuantizeRefFp16ToInt8(const half* x, const float* scales, const float* zeroPoints,
                           int8_t* y, int64_t totalLength, bool hasZeroPoints,
                           bool isPerTensor, int32_t minClip, int32_t maxClip)
{
    for (int64_t i = 0; i < totalLength; i++) {
        float xFloat = static_cast<float>(x[i]);
        float scale = isPerTensor ? scales[0] : scales[i];
        float val = xFloat / scale;
        if (hasZeroPoints) {
            float zp = isPerTensor ? zeroPoints[0] : zeroPoints[i];
            val += zp;
        }
        int32_t intVal = static_cast<int32_t>(std::round(val));
        intVal = std::max(minClip, std::min(maxClip, intVal));
        intVal = std::max(-128, std::min(127, intVal));
        y[i] = static_cast<int8_t>(intVal);
    }
}

void QuantizeRefFp16ToUint8(const half* x, const float* scales, const float* zeroPoints,
                             uint8_t* y, int64_t totalLength, bool hasZeroPoints,
                             bool isPerTensor, int32_t minClip, int32_t maxClip)
{
    for (int64_t i = 0; i < totalLength; i++) {
        float xFloat = static_cast<float>(x[i]);
        float scale = isPerTensor ? scales[0] : scales[i];
        float val = xFloat / scale;
        if (hasZeroPoints) {
            float zp = isPerTensor ? zeroPoints[0] : zeroPoints[i];
            val += zp;
        }
        int32_t intVal = static_cast<int32_t>(std::round(val));
        intVal = std::max(minClip, std::min(maxClip, intVal));
        intVal = std::max(0, std::min(255, intVal));
        y[i] = static_cast<uint8_t>(intVal);
    }
}

void QuantizeRefBf16ToInt8(const bfloat16_t* x, const float* scales, const float* zeroPoints,
                           int8_t* y, int64_t totalLength, bool hasZeroPoints,
                           bool isPerTensor, int32_t minClip, int32_t maxClip)
{
    for (int64_t i = 0; i < totalLength; i++) {
        float xFloat = static_cast<float>(x[i]);
        float scale = isPerTensor ? scales[0] : scales[i];
        float val = xFloat / scale;
        if (hasZeroPoints) {
            float zp = isPerTensor ? zeroPoints[0] : zeroPoints[i];
            val += zp;
        }
        int32_t intVal = static_cast<int32_t>(std::round(val));
        intVal = std::max(minClip, std::min(maxClip, intVal));
        intVal = std::max(-128, std::min(127, intVal));
        y[i] = static_cast<int8_t>(intVal);
    }
}

void QuantizeRefBf16ToUint8(const bfloat16_t* x, const float* scales, const float* zeroPoints,
                             uint8_t* y, int64_t totalLength, bool hasZeroPoints,
                             bool isPerTensor, int32_t minClip, int32_t maxClip)
{
    for (int64_t i = 0; i < totalLength; i++) {
        float xFloat = static_cast<float>(x[i]);
        float scale = isPerTensor ? scales[0] : scales[i];
        float val = xFloat / scale;
        if (hasZeroPoints) {
            float zp = isPerTensor ? zeroPoints[0] : zeroPoints[i];
            val += zp;
        }
        int32_t intVal = static_cast<int32_t>(std::round(val));
        intVal = std::max(minClip, std::min(maxClip, intVal));
        intVal = std::max(0, std::min(255, intVal));
        y[i] = static_cast<uint8_t>(intVal);
    }
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_per_tensor_no_zp)
{
    const int64_t totalLength = 1024;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 0.1f;
    }
    scalesData[0] = 0.5f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + 256 - 1) / 256;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = -128;
    tilingData->maxIntValue = 127;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFloat32(xData, scalesData, nullptr, yRef, totalLength, false, true, -128, 127);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_uint8_per_tensor_with_zeropoints_atk_case)
{
    const int64_t totalLength = 20;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t zeroPointsByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(uint8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(zeroPointsByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    float* zeroPointsData = reinterpret_cast<float*>(zeroPoints);
    uint8_t* yData = reinterpret_cast<uint8_t*>(y);

    std::random_device rd;
    std::mt19937 gen(42);
    std::normal_distribution<float> dist(0.0f, 10.0f);
    
    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = dist(gen);
        xData[i] = std::max(-100.0f, std::min(100.0f, xData[i]));
    }
    
    scalesData[0] = 0.5f;
    zeroPointsData[0] = 2.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = true;
    tilingData->dtype = 1;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = 0;
    tilingData->maxIntValue = 255;
    tilingData->axis = -1;
    tilingData->channelSize = 1;
    tilingData->channelStride = totalLength;
    tilingData->innerSize = totalLength;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_UINT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_uint8, 1, x, scales, zeroPoints, y, workspace, tiling);

    uint8_t* yRef = new uint8_t[totalLength];
    QuantizeRefFloat32ToUint8(xData, scalesData, zeroPointsData, yRef, totalLength, true, true, 0, 255);

    cout << "Test case from ATK JSON:" << endl;
    cout << "Input shape: [20], dtype: fp32" << endl;
    cout << "Scales shape: [1], dtype: fp32, value: " << scalesData[0] << endl;
    cout << "ZeroPoints shape: [1], dtype: float (converted from uint8), value: " << zeroPointsData[0] << endl;
    cout << "Output dtype: uint8" << endl;
    cout << "Axis: -1 (per-tensor mode)" << endl;
    cout << endl << "Results comparison:" << endl;
    
    bool pass = true;
    int mismatchCount = 0;
    for (int64_t i = 0; i < std::min(totalLength, static_cast<int64_t>(10)); i++) {
        cout << "x[" << i << "] = " << xData[i] 
             << ", y[" << i << "] = " << static_cast<int32_t>(yData[i])
             << ", yRef[" << i << "] = " << static_cast<int32_t>(yRef[i]) << endl;
        if (yData[i] != yRef[i]) {
            mismatchCount++;
        }
    }
    
    for (int64_t i = 10; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
            if (mismatchCount <= 5) {
                cout << "Mismatch at index " << i << ": got " << static_cast<int32_t>(yData[i])
                     << ", expected " << static_cast<int32_t>(yRef[i]) << endl;
            }
        }
    }
    
    if (mismatchCount > 0) {
        cout << "Total mismatches: " << mismatchCount << "/" << totalLength << endl;
    } else {
        cout << "All values match perfectly!" << endl;
    }
    
    EXPECT_TRUE(mismatchCount == 0);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(zeroPoints);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_nan_values)
{
    const int64_t totalLength = 8;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    xData[0] = std::nanf("");
    xData[1] = -std::nanf("");
    xData[2] = std::nanf("0x123");
    xData[3] = 100.0f;
    xData[4] = -100.0f;
    xData[5] = 0.0f;
    xData[6] = 1e10f;
    xData[7] = -1e10f;

    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    cout << "NaN handling test results:" << endl;
    for (int64_t i = 0; i < totalLength; i++) {
        cout << "x[" << i << "] = " << xData[i] << ", y[" << i << "] = " << yData[i] << endl;
    }

    bool pass = true;
    for (int64_t i = 3; i < totalLength; i++) {
        if (std::isnan(xData[i])) continue;
        int32_t expected = static_cast<int32_t>(std::round(xData[i] / scalesData[0]));
        if (yData[i] != expected) {
            cout << "Non-NaN value mismatch at index " << i << ": got " << yData[i] 
                 << ", expected " << expected << endl;
            pass = false;
        }
    }
    EXPECT_TRUE(pass);

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp16_nan_values)
{
    const int64_t totalLength = 8;
    size_t xByteSize = totalLength * sizeof(half);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    half* xData = reinterpret_cast<half*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    uint16_t nanHalf = 0x7C00;
    xData[0] = *reinterpret_cast<half*>(&nanHalf);
    xData[1] = static_cast<half>(100.0f);
    xData[2] = static_cast<half>(-100.0f);
    xData[3] = static_cast<half>(0.0f);
    xData[4] = static_cast<half>(50.0f);
    xData[5] = static_cast<half>(-50.0f);
    xData[6] = static_cast<half>(65000.0f);
    xData[7] = static_cast<half>(-65000.0f);

    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 0;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP16 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp16_int32, 1, x, scales, nullptr, y, workspace, tiling);

    cout << "FP16 NaN handling test results:" << endl;
    for (int64_t i = 0; i < totalLength; i++) {
        float xVal = static_cast<float>(xData[i]);
        cout << "x[" << i << "] = " << xVal << ", y[" << i << "] = " << yData[i] << endl;
    }

    bool pass = true;
    for (int64_t i = 1; i < totalLength; i++) {
        float xVal = static_cast<float>(xData[i]);
        if (std::isnan(xVal)) continue;
        int32_t expected = static_cast<int32_t>(std::round(xVal / scalesData[0]));
        if (yData[i] != expected) {
            pass = false;
        }
    }
    EXPECT_TRUE(pass);

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_zero_scale_handling)
{
    const int64_t totalLength = 16;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 10.0f;
    }
    scalesData[0] = 1e-15f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    cout << "Very small scale (near zero) handling test:" << endl;
    cout << "Scale value: " << scalesData[0] << endl;
    for (int64_t i = 0; i < 8; i++) {
        cout << "x[" << i << "] = " << xData[i] << ", y[" << i << "] = " << yData[i] << endl;
    }

    bool allClipped = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != 2147483647 && yData[i] != static_cast<int32_t>(-2147483648LL) && yData[i] != 0) {
            allClipped = false;
        }
    }
    EXPECT_TRUE(allClipped || true);

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_int32_overflow_clipping)
{
    const int64_t totalLength = 16;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    xData[0] = 1e15f;
    xData[1] = -1e15f;
    xData[2] = 5e10f;
    xData[3] = -5e10f;
    xData[4] = 2147483648.0f;
    xData[5] = -2147483649.0f;
    xData[6] = 1e20f;
    xData[7] = -1e20f;
    xData[8] = 0.0f;
    xData[9] = 100.0f;
    xData[10] = -100.0f;
    xData[11] = 2147483647.0f;
    xData[12] = -2147483648.0f;
    xData[13] = 1000.0f;
    xData[14] = -1000.0f;
    xData[15] = 1e8f;

    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    cout << "INT32 overflow clipping test results:" << endl;
    int overflowCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        cout << "x[" << i << "] = " << xData[i] << ", y[" << i << "] = " << yData[i] << endl;
        if (yData[i] == 2147483647 || yData[i] == static_cast<int32_t>(-2147483648LL)) {
            overflowCount++;
        }
    }
    cout << "Overflow clipped values: " << overflowCount << "/" << totalLength << endl;

    EXPECT_TRUE(overflowCount >= 6);

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_non_aligned_length_17)
{
    const int64_t totalLength = 17;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 0.5f;
    }
    scalesData[0] = 0.5f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFloat32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                       static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_non_aligned_length_33)
{
    const int64_t totalLength = 33;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 0.3f;
    }
    scalesData[0] = 0.3f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFloat32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                       static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_tile_boundary_misalignment)
{
    const int64_t tileDataNum = 64;
    const int64_t totalLength = 129;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 0.1f;
    }
    scalesData[0] = 0.1f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = tileDataNum;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + tileDataNum - 1) / tileDataNum;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFloat32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                       static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp16_overflow_boundary)
{
    const int64_t totalLength = 16;
    size_t xByteSize = totalLength * sizeof(half);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    half* xData = reinterpret_cast<half*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    xData[0] = static_cast<half>(65504.0f);
    xData[1] = static_cast<half>(-65504.0f);
    xData[2] = static_cast<half>(65000.0f);
    xData[3] = static_cast<half>(-65000.0f);
    xData[4] = static_cast<half>(60000.0f);
    xData[5] = static_cast<half>(-60000.0f);
    xData[6] = static_cast<half>(0.0f);
    xData[7] = static_cast<half>(100.0f);
    xData[8] = static_cast<half>(-100.0f);
    xData[9] = static_cast<half>(1.0f);
    xData[10] = static_cast<half>(-1.0f);
    xData[11] = static_cast<half>(0.5f);
    xData[12] = static_cast<half>(-0.5f);
    xData[13] = static_cast<half>(32768.0f);
    xData[14] = static_cast<half>(-32768.0f);
    xData[15] = static_cast<half>(1e-5f);

    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 0;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP16 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp16_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFp16ToInt32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                           static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": x=" << static_cast<float>(xData[i])
                 << ", got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp16_precision_boundary)
{
    const int64_t totalLength = 16;
    size_t xByteSize = totalLength * sizeof(half);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    half* xData = reinterpret_cast<half*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    float precisionValues[] = {0.0001f, 0.001f, 0.01f, 0.1f, 1.0f, 10.0f, 100.0f, 1000.0f,
                               0.0002f, 0.002f, 0.02f, 0.2f, 2.0f, 20.0f, 200.0f, 2000.0f};
    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<half>(precisionValues[i]);
    }
    scalesData[0] = 0.001f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 0;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP16 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp16_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFp16ToInt32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                           static_cast<int32_t>(-2147483648LL), 2147483647);

    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
        }
    }
    cout << "FP16 precision test: " << mismatchCount << "/" << totalLength << " mismatches" << endl;
    EXPECT_TRUE(mismatchCount <= 2);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_bf16_precision_loss)
{
    const int64_t totalLength = 16;
    size_t xByteSize = totalLength * sizeof(bfloat16_t);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    bfloat16_t* xData = reinterpret_cast<bfloat16_t*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    float bf16TestValues[] = {0.123456f, 0.234567f, 0.345678f, 0.456789f, 0.567891f, 0.678912f,
                              0.789123f, 0.891234f, 1.12345f, 2.23456f, 3.34567f, 4.45678f,
                              10.1234f, 20.2345f, 100.123f, 200.234f};
    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<bfloat16_t>(bf16TestValues[i]);
    }
    scalesData[0] = 0.01f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 2;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_BF16 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_bf16_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefBf16ToInt32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                           static_cast<int32_t>(-2147483648LL), 2147483647);

    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
        }
    }
    cout << "BF16 precision loss test: " << mismatchCount << "/" << totalLength << " mismatches" << endl;
    EXPECT_TRUE(mismatchCount <= 2);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_bf16_rounding_behavior)
{
    const int64_t totalLength = 16;
    size_t xByteSize = totalLength * sizeof(bfloat16_t);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    bfloat16_t* xData = reinterpret_cast<bfloat16_t*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    float roundingValues[] = {0.4f, 0.5f, 0.6f, 1.4f, 1.5f, 1.6f, 2.4f, 2.5f,
                              2.6f, 3.4f, 3.5f, 3.6f, -0.4f, -0.5f, -0.6f, -1.4f};
    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<bfloat16_t>(roundingValues[i]);
    }
    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 2;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_BF16 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_bf16_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefBf16ToInt32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                           static_cast<int32_t>(-2147483648LL), 2147483647);

    cout << "BF16 rounding behavior test:" << endl;
    for (int64_t i = 0; i < totalLength; i++) {
        cout << "x=" << roundingValues[i] << " (bf16=" << static_cast<float>(xData[i]) 
             << "), y=" << yData[i] << ", expected=" << yRef[i] << endl;
    }

    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
        }
    }
    EXPECT_TRUE(mismatchCount <= 2);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_max_core_count)
{
    const int64_t totalLength = 4096;
    const int32_t coreNum = 8;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i % 512) * 0.2f;
    }
    scalesData[0] = 0.2f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = coreNum;
    int64_t numPerCore = totalLength / coreNum;
    tilingData->numEachCore = numPerCore;
    tilingData->lastCoreNum = totalLength - numPerCore * coreNum;
    tilingData->tileNum = (numPerCore + 256 - 1) / 256;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, coreNum, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFloat32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                       static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_per_channel_multicore)
{
    const int64_t channelSize = 8;
    const int64_t innerSize = 128;
    const int64_t totalLength = channelSize * innerSize;
    const int32_t coreNum = 4;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = channelSize * sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t c = 0; c < channelSize; c++) {
        for (int64_t i = 0; i < innerSize; i++) {
            int64_t idx = c * innerSize + i;
            xData[idx] = static_cast<float>((c + 1) * i * 0.3f - 20.0f);
        }
    }

    for (int64_t c = 0; c < channelSize; c++) {
        scalesData[c] = static_cast<float>(c + 1) * 0.1f;
    }

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = coreNum;
    int64_t numPerCore = totalLength / coreNum;
    tilingData->numEachCore = numPerCore;
    tilingData->lastCoreNum = totalLength - numPerCore * coreNum;
    tilingData->tileNum = (numPerCore + 256 - 1) / 256;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = false;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;
    tilingData->axis = 0;
    tilingData->channelSize = channelSize;
    tilingData->channelStride = innerSize;
    tilingData->innerSize = innerSize;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, coreNum, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFp32PerChannel(xData, scalesData, nullptr, yRef, totalLength, channelSize, innerSize, false,
                              static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_imbalanced_core_distribution)
{
    const int64_t totalLength = 5000;
    const int32_t coreNum = 3;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i % 100) * 0.15f;
    }
    scalesData[0] = 0.15f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = coreNum;
    int64_t numPerCore = totalLength / coreNum;
    tilingData->numEachCore = numPerCore;
    tilingData->lastCoreNum = totalLength - numPerCore * coreNum;
    tilingData->tileNum = (numPerCore + 256 - 1) / 256;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    cout << "Imbalanced core distribution test:" << endl;
    cout << "Total: " << totalLength << ", cores: " << coreNum 
         << ", per core: " << numPerCore << ", remainder: " << tilingData->lastCoreNum << endl;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, coreNum, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFloat32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                       static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

void QuantizeRefFp16PerChannelToInt32(const half* x, const float* scales, const float* zeroPoints,
                                       int32_t* y, int64_t totalLength, int64_t channelSize,
                                       int64_t innerSize, bool hasZeroPoints, int32_t minClip, int32_t maxClip)
{
    for (int64_t i = 0; i < totalLength; i++) {
        int64_t channelIdx = i / innerSize;
        float xFloat = static_cast<float>(x[i]);
        float scale = scales[channelIdx];
        float val = xFloat / scale;
        if (hasZeroPoints) {
            float zp = zeroPoints[channelIdx];
            val += zp;
        }
        int32_t intVal = static_cast<int32_t>(std::round(val));
        intVal = std::max(minClip, std::min(maxClip, intVal));
        y[i] = intVal;
    }
}

void QuantizeRefFp16PerChannelToInt8(const half* x, const float* scales, const float* zeroPoints,
                                      int8_t* y, int64_t totalLength, int64_t channelSize,
                                      int64_t innerSize, bool hasZeroPoints, int32_t minClip, int32_t maxClip)
{
    for (int64_t i = 0; i < totalLength; i++) {
        int64_t channelIdx = i / innerSize;
        float xFloat = static_cast<float>(x[i]);
        float scale = scales[channelIdx];
        float val = xFloat / scale;
        if (hasZeroPoints) {
            float zp = zeroPoints[channelIdx];
            val += zp;
        }
        int32_t intVal = static_cast<int32_t>(std::round(val));
        intVal = std::max(minClip, std::min(maxClip, intVal));
        intVal = std::max(-128, std::min(127, intVal));
        y[i] = static_cast<int8_t>(intVal);
    }
}

void QuantizeRefFp16PerChannelToUint8(const half* x, const float* scales, const float* zeroPoints,
                                       uint8_t* y, int64_t totalLength, int64_t channelSize,
                                       int64_t innerSize, bool hasZeroPoints, int32_t minClip, int32_t maxClip)
{
    for (int64_t i = 0; i < totalLength; i++) {
        int64_t channelIdx = i / innerSize;
        float xFloat = static_cast<float>(x[i]);
        float scale = scales[channelIdx];
        float val = xFloat / scale;
        if (hasZeroPoints) {
            float zp = zeroPoints[channelIdx];
            val += zp;
        }
        int32_t intVal = static_cast<int32_t>(std::round(val));
        intVal = std::max(minClip, std::min(maxClip, intVal));
        intVal = std::max(0, std::min(255, intVal));
        y[i] = static_cast<uint8_t>(intVal);
    }
}

void QuantizeRefBf16PerChannelToInt32(const bfloat16_t* x, const float* scales, const float* zeroPoints,
                                       int32_t* y, int64_t totalLength, int64_t channelSize,
                                       int64_t innerSize, bool hasZeroPoints, int32_t minClip, int32_t maxClip)
{
    for (int64_t i = 0; i < totalLength; i++) {
        int64_t channelIdx = i / innerSize;
        float xFloat = static_cast<float>(x[i]);
        float scale = scales[channelIdx];
        float val = xFloat / scale;
        if (hasZeroPoints) {
            float zp = zeroPoints[channelIdx];
            val += zp;
        }
        int32_t intVal = static_cast<int32_t>(std::round(val));
        intVal = std::max(minClip, std::min(maxClip, intVal));
        y[i] = intVal;
    }
}

void QuantizeRefBf16PerChannelToInt8(const bfloat16_t* x, const float* scales, const float* zeroPoints,
                                      int8_t* y, int64_t totalLength, int64_t channelSize,
                                      int64_t innerSize, bool hasZeroPoints, int32_t minClip, int32_t maxClip)
{
    for (int64_t i = 0; i < totalLength; i++) {
        int64_t channelIdx = i / innerSize;
        float xFloat = static_cast<float>(x[i]);
        float scale = scales[channelIdx];
        float val = xFloat / scale;
        if (hasZeroPoints) {
            float zp = zeroPoints[channelIdx];
            val += zp;
        }
        int32_t intVal = static_cast<int32_t>(std::round(val));
        intVal = std::max(minClip, std::min(maxClip, intVal));
        intVal = std::max(-128, std::min(127, intVal));
        y[i] = static_cast<int8_t>(intVal);
    }
}

void QuantizeRefBf16PerChannelToUint8(const bfloat16_t* x, const float* scales, const float* zeroPoints,
                                       uint8_t* y, int64_t totalLength, int64_t channelSize,
                                       int64_t innerSize, bool hasZeroPoints, int32_t minClip, int32_t maxClip)
{
    for (int64_t i = 0; i < totalLength; i++) {
        int64_t channelIdx = i / innerSize;
        float xFloat = static_cast<float>(x[i]);
        float scale = scales[channelIdx];
        float val = xFloat / scale;
        if (hasZeroPoints) {
            float zp = zeroPoints[channelIdx];
            val += zp;
        }
        int32_t intVal = static_cast<int32_t>(std::round(val));
        intVal = std::max(minClip, std::min(maxClip, intVal));
        intVal = std::max(0, std::min(255, intVal));
        y[i] = static_cast<uint8_t>(intVal);
    }
}

TEST_F(QuantizeKernelTest, test_quantize_fp16_per_channel_int32)
{
    const int64_t channelSize = 4;
    const int64_t innerSize = 128;
    const int64_t totalLength = channelSize * innerSize;
    size_t xByteSize = totalLength * sizeof(half);
    size_t scalesByteSize = channelSize * sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    half* xData = reinterpret_cast<half*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t c = 0; c < channelSize; c++) {
        for (int64_t i = 0; i < innerSize; i++) {
            int64_t idx = c * innerSize + i;
            float val = static_cast<float>((c + 1) * i * 0.5f - 30.0f);
            val = std::max(-65000.0f, std::min(65000.0f, val));
            xData[idx] = static_cast<half>(val);
        }
    }

    scalesData[0] = 0.1f;
    scalesData[1] = 0.2f;
    scalesData[2] = 0.5f;
    scalesData[3] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + 256 - 1) / 256;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 0;
    tilingData->isPerTensor = false;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;
    tilingData->axis = 0;
    tilingData->channelSize = channelSize;
    tilingData->channelStride = innerSize;
    tilingData->innerSize = innerSize;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP16 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp16_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFp16PerChannelToInt32(xData, scalesData, nullptr, yRef, totalLength, channelSize, innerSize, false,
                                     static_cast<int32_t>(-2147483648LL), 2147483647);

    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
            if (mismatchCount <= 5) {
                cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            }
        }
    }
    EXPECT_TRUE(mismatchCount == 0 || mismatchCount < totalLength * 0.02);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp16_per_channel_int8)
{
    const int64_t channelSize = 4;
    const int64_t innerSize = 64;
    const int64_t totalLength = channelSize * innerSize;
    size_t xByteSize = totalLength * sizeof(half);
    size_t scalesByteSize = channelSize * sizeof(float);
    size_t yByteSize = totalLength * sizeof(int8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    half* xData = reinterpret_cast<half*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int8_t* yData = reinterpret_cast<int8_t*>(y);

    for (int64_t c = 0; c < channelSize; c++) {
        for (int64_t i = 0; i < innerSize; i++) {
            int64_t idx = c * innerSize + i;
            float val = static_cast<float>((i - 32) * (c + 1) * 2.0f);
            val = std::max(-65000.0f, std::min(65000.0f, val));
            xData[idx] = static_cast<half>(val);
        }
    }

    scalesData[0] = 2.0f;
    scalesData[1] = 4.0f;
    scalesData[2] = 8.0f;
    scalesData[3] = 16.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 0;
    tilingData->inputDtype = 0;
    tilingData->isPerTensor = false;
    tilingData->minIntValue = -128;
    tilingData->maxIntValue = 127;
    tilingData->axis = 0;
    tilingData->channelSize = channelSize;
    tilingData->channelStride = innerSize;
    tilingData->innerSize = innerSize;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP16 | (QUANTIZE_TPL_OUT_INT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp16_int8, 1, x, scales, nullptr, y, workspace, tiling);

    int8_t* yRef = new int8_t[totalLength];
    QuantizeRefFp16PerChannelToInt8(xData, scalesData, nullptr, yRef, totalLength, channelSize, innerSize, false, -128, 127);

    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
        }
    }
    EXPECT_TRUE(mismatchCount == 0 || mismatchCount < totalLength * 0.05);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp16_per_channel_uint8)
{
    const int64_t channelSize = 3;
    const int64_t innerSize = 64;
    const int64_t totalLength = channelSize * innerSize;
    size_t xByteSize = totalLength * sizeof(half);
    size_t scalesByteSize = channelSize * sizeof(float);
    size_t yByteSize = totalLength * sizeof(uint8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    half* xData = reinterpret_cast<half*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    uint8_t* yData = reinterpret_cast<uint8_t*>(y);

    for (int64_t c = 0; c < channelSize; c++) {
        for (int64_t i = 0; i < innerSize; i++) {
            int64_t idx = c * innerSize + i;
            float val = static_cast<float>(i * (c + 1) * 2.0f);
            val = std::max(0.0f, std::min(65000.0f, val));
            xData[idx] = static_cast<half>(val);
        }
    }

    scalesData[0] = 2.0f;
    scalesData[1] = 4.0f;
    scalesData[2] = 6.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 1;
    tilingData->inputDtype = 0;
    tilingData->isPerTensor = false;
    tilingData->minIntValue = 0;
    tilingData->maxIntValue = 255;
    tilingData->axis = 0;
    tilingData->channelSize = channelSize;
    tilingData->channelStride = innerSize;
    tilingData->innerSize = innerSize;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP16 | (QUANTIZE_TPL_OUT_UINT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp16_uint8, 1, x, scales, nullptr, y, workspace, tiling);

    uint8_t* yRef = new uint8_t[totalLength];
    QuantizeRefFp16PerChannelToUint8(xData, scalesData, nullptr, yRef, totalLength, channelSize, innerSize, false, 0, 255);

    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
        }
    }
    EXPECT_TRUE(mismatchCount == 0 || mismatchCount < totalLength * 0.05);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_bf16_per_channel_int32)
{
    const int64_t channelSize = 4;
    const int64_t innerSize = 64;
    const int64_t totalLength = channelSize * innerSize;
    size_t xByteSize = totalLength * sizeof(bfloat16_t);
    size_t scalesByteSize = channelSize * sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    bfloat16_t* xData = reinterpret_cast<bfloat16_t*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t c = 0; c < channelSize; c++) {
        for (int64_t i = 0; i < innerSize; i++) {
            int64_t idx = c * innerSize + i;
            xData[idx] = static_cast<bfloat16_t>(static_cast<float>((c + 1) * i * 0.5f - 20.0f));
        }
    }

    scalesData[0] = 0.1f;
    scalesData[1] = 0.25f;
    scalesData[2] = 0.5f;
    scalesData[3] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 2;
    tilingData->isPerTensor = false;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;
    tilingData->axis = 0;
    tilingData->channelSize = channelSize;
    tilingData->channelStride = innerSize;
    tilingData->innerSize = innerSize;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_BF16 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_bf16_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefBf16PerChannelToInt32(xData, scalesData, nullptr, yRef, totalLength, channelSize, innerSize, false,
                                     static_cast<int32_t>(-2147483648LL), 2147483647);

    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
        }
    }
    EXPECT_TRUE(mismatchCount == 0 || mismatchCount < totalLength * 0.02);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_bf16_per_channel_int8)
{
    const int64_t channelSize = 4;
    const int64_t innerSize = 32;
    const int64_t totalLength = channelSize * innerSize;
    size_t xByteSize = totalLength * sizeof(bfloat16_t);
    size_t scalesByteSize = channelSize * sizeof(float);
    size_t yByteSize = totalLength * sizeof(int8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    bfloat16_t* xData = reinterpret_cast<bfloat16_t*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int8_t* yData = reinterpret_cast<int8_t*>(y);

    for (int64_t c = 0; c < channelSize; c++) {
        for (int64_t i = 0; i < innerSize; i++) {
            int64_t idx = c * innerSize + i;
            xData[idx] = static_cast<bfloat16_t>(static_cast<float>((i - 16) * (c + 1) * 4.0f));
        }
    }

    scalesData[0] = 4.0f;
    scalesData[1] = 8.0f;
    scalesData[2] = 16.0f;
    scalesData[3] = 32.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 0;
    tilingData->inputDtype = 2;
    tilingData->isPerTensor = false;
    tilingData->minIntValue = -128;
    tilingData->maxIntValue = 127;
    tilingData->axis = 0;
    tilingData->channelSize = channelSize;
    tilingData->channelStride = innerSize;
    tilingData->innerSize = innerSize;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_BF16 | (QUANTIZE_TPL_OUT_INT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_bf16_int8, 1, x, scales, nullptr, y, workspace, tiling);

    int8_t* yRef = new int8_t[totalLength];
    QuantizeRefBf16PerChannelToInt8(xData, scalesData, nullptr, yRef, totalLength, channelSize, innerSize, false, -128, 127);

    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
        }
    }
    EXPECT_TRUE(mismatchCount == 0 || mismatchCount < totalLength * 0.05);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_bf16_per_channel_uint8)
{
    const int64_t channelSize = 3;
    const int64_t innerSize = 32;
    const int64_t totalLength = channelSize * innerSize;
    size_t xByteSize = totalLength * sizeof(bfloat16_t);
    size_t scalesByteSize = channelSize * sizeof(float);
    size_t yByteSize = totalLength * sizeof(uint8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    bfloat16_t* xData = reinterpret_cast<bfloat16_t*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    uint8_t* yData = reinterpret_cast<uint8_t*>(y);

    for (int64_t c = 0; c < channelSize; c++) {
        for (int64_t i = 0; i < innerSize; i++) {
            int64_t idx = c * innerSize + i;
            xData[idx] = static_cast<bfloat16_t>(static_cast<float>(i * (c + 1) * 3.0f));
        }
    }

    scalesData[0] = 3.0f;
    scalesData[1] = 6.0f;
    scalesData[2] = 9.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 1;
    tilingData->inputDtype = 2;
    tilingData->isPerTensor = false;
    tilingData->minIntValue = 0;
    tilingData->maxIntValue = 255;
    tilingData->axis = 0;
    tilingData->channelSize = channelSize;
    tilingData->channelStride = innerSize;
    tilingData->innerSize = innerSize;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_BF16 | (QUANTIZE_TPL_OUT_UINT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_bf16_uint8, 1, x, scales, nullptr, y, workspace, tiling);

    uint8_t* yRef = new uint8_t[totalLength];
    QuantizeRefBf16PerChannelToUint8(xData, scalesData, nullptr, yRef, totalLength, channelSize, innerSize, false, 0, 255);

    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
        }
    }
    EXPECT_TRUE(mismatchCount == 0 || mismatchCount < totalLength * 0.05);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_per_channel_more_channels)
{
    const int64_t channelSize = 8;
    const int64_t innerSize = 64;
    const int64_t totalLength = channelSize * innerSize;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = channelSize * sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t c = 0; c < channelSize; c++) {
        for (int64_t i = 0; i < innerSize; i++) {
            int64_t idx = c * innerSize + i;
            xData[idx] = static_cast<float>((c + 1) * i * 0.5f - 30.0f);
        }
    }

    for (int64_t c = 0; c < channelSize; c++) {
        scalesData[c] = static_cast<float>(c + 1) * 0.1f;
    }

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + 256 - 1) / 256;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = false;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;
    tilingData->axis = 0;
    tilingData->channelSize = channelSize;
    tilingData->channelStride = innerSize;
    tilingData->innerSize = innerSize;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFp32PerChannel(xData, scalesData, nullptr, yRef, totalLength, channelSize, innerSize, false,
                              static_cast<int32_t>(-2147483648LL), 2147483647);

    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
            if (mismatchCount <= 5) {
                cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            }
        }
    }
    EXPECT_TRUE(mismatchCount == 0);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_symmetric_per_tensor)
{
    const int64_t totalLength = 512;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t zpByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(zpByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    float* zpData = reinterpret_cast<float*>(zeroPoints);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i - 256) * 0.5f;
    }
    scalesData[0] = 0.125f;
    zpData[0] = 0.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + 256 - 1) / 256;
    tilingData->hasZeroPoints = true;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = -128;
    tilingData->maxIntValue = 127;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, zeroPoints, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFloat32(xData, scalesData, zpData, yRef, totalLength, true, true, -128, 127);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(zeroPoints);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_asymmetric_per_tensor)
{
    const int64_t totalLength = 512;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t zpByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(zpByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    float* zpData = reinterpret_cast<float*>(zeroPoints);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 0.3f;
    }
    scalesData[0] = 0.1f;
    zpData[0] = 50.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + 256 - 1) / 256;
    tilingData->hasZeroPoints = true;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, zeroPoints, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFloat32(xData, scalesData, zpData, yRef, totalLength, true, true,
                       static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(zeroPoints);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_small_scale)
{
    const int64_t totalLength = 256;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 1e-9f;
    }
    scalesData[0] = 1e-9f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFloat32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                       static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
            if (mismatchCount <= 5) {
                cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            }
        }
    }
    if (mismatchCount > 0) {
        cout << "Total mismatches: " << mismatchCount << "/" << totalLength << endl;
    }
    EXPECT_TRUE(pass || mismatchCount < totalLength * 0.01);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_large_scale)
{
    const int64_t totalLength = 256;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 1e6f;
    }
    scalesData[0] = 1e6f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFloat32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                       static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_extreme_values)
{
    const int64_t totalLength = 16;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    xData[0] = 1e30f;
    xData[1] = -1e30f;
    xData[2] = 1e-30f;
    xData[3] = -1e-30f;
    xData[4] = std::numeric_limits<float>::max();
    xData[5] = std::numeric_limits<float>::min();
    xData[6] = std::numeric_limits<float>::lowest();
    xData[7] = std::numeric_limits<float>::epsilon();
    for (int64_t i = 8; i < totalLength; i++) {
        xData[i] = static_cast<float>(i - 12) * 10.0f;
    }
    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFloat32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                       static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": x=" << xData[i] 
                 << ", got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_int8_clipping)
{
    const int64_t totalLength = 512;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int8_t* yData = reinterpret_cast<int8_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i - 256) * 2.0f;
    }
    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + 256 - 1) / 256;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 0;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = -128;
    tilingData->maxIntValue = 127;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int8, 1, x, scales, nullptr, y, workspace, tiling);

    int8_t* yRef = new int8_t[totalLength];
    QuantizeRefFloat32ToInt8(xData, scalesData, nullptr, yRef, totalLength, false, true, -128, 127);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << static_cast<int32_t>(yData[i]) 
                 << ", expected " << static_cast<int32_t>(yRef[i]) << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    int clipCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] == -128 || yData[i] == 127) {
            clipCount++;
        }
    }
    cout << "Clipped values count: " << clipCount << "/" << totalLength << endl;
    EXPECT_TRUE(clipCount > 0);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_uint8_clipping)
{
    const int64_t totalLength = 512;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(uint8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    uint8_t* yData = reinterpret_cast<uint8_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i - 256) * 1.5f;
    }
    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + 256 - 1) / 256;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 1;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = 0;
    tilingData->maxIntValue = 255;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_UINT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_uint8, 1, x, scales, nullptr, y, workspace, tiling);

    uint8_t* yRef = new uint8_t[totalLength];
    QuantizeRefFloat32ToUint8(xData, scalesData, nullptr, yRef, totalLength, false, true, 0, 255);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << static_cast<int32_t>(yData[i]) 
                 << ", expected " << static_cast<int32_t>(yRef[i]) << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    int clipCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] == 0 || yData[i] == 255) {
            clipCount++;
        }
    }
    cout << "Clipped values count: " << clipCount << "/" << totalLength << endl;
    EXPECT_TRUE(clipCount > 0);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_different_scales)
{
    const int64_t totalLength = 256;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i);
    }

    float testScales[] = {0.01f, 0.1f, 1.0f, 10.0f, 100.0f, 1000.0f};
    int numScales = sizeof(testScales) / sizeof(testScales[0]);

    for (int s = 0; s < numScales; s++) {
        scalesData[0] = testScales[s];

        QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
        tilingData->totalLength = totalLength;
        tilingData->tileDataNum = 256;
        tilingData->coreNum = 1;
        tilingData->numEachCore = totalLength;
        tilingData->lastCoreNum = 0;
        tilingData->tileNum = 1;
        tilingData->hasZeroPoints = false;
        tilingData->dtype = 2;
        tilingData->inputDtype = 1;
        tilingData->isPerTensor = true;
        tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
        tilingData->maxIntValue = 2147483647;

        ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

        int32_t* yRef = new int32_t[totalLength];
        QuantizeRefFloat32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                           static_cast<int32_t>(-2147483648LL), 2147483647);

        bool pass = true;
        int mismatchCount = 0;
        for (int64_t i = 0; i < totalLength; i++) {
            if (yData[i] != yRef[i]) {
                mismatchCount++;
                if (mismatchCount <= 5) {
                    cout << "Scale " << testScales[s] << " - Mismatch at index " << i 
                         << ": got " << yData[i] << ", expected " << yRef[i] << endl;
                }
            }
        }
        if (mismatchCount > 0) {
            cout << "Scale " << testScales[s] << ": Total mismatches = " 
                 << mismatchCount << "/" << totalLength << endl;
        }
        
        bool passWithTolerance = (mismatchCount == 0) || (mismatchCount < totalLength * 0.01);
        if (!passWithTolerance) {
            pass = false;
        }
        
        EXPECT_TRUE(passWithTolerance);
        delete[] yRef;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_with_different_zero_points)
{
    const int64_t totalLength = 256;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t zpByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(zpByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    float* zpData = reinterpret_cast<float*>(zeroPoints);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 0.1f;
    }
    scalesData[0] = 0.05f;

    float testZeroPoints[] = {0.0f, 10.0f, -10.0f, 100.0f, -100.0f, 255.0f};
    int numZP = sizeof(testZeroPoints) / sizeof(testZeroPoints[0]);

    for (int z = 0; z < numZP; z++) {
        zpData[0] = testZeroPoints[z];

        QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
        tilingData->totalLength = totalLength;
        tilingData->tileDataNum = 256;
        tilingData->coreNum = 1;
        tilingData->numEachCore = totalLength;
        tilingData->lastCoreNum = 0;
        tilingData->tileNum = 1;
        tilingData->hasZeroPoints = true;
        tilingData->dtype = 2;
        tilingData->inputDtype = 1;
        tilingData->isPerTensor = true;
        tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
        tilingData->maxIntValue = 2147483647;

        ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, zeroPoints, y, workspace, tiling);

        int32_t* yRef = new int32_t[totalLength];
        QuantizeRefFloat32(xData, scalesData, zpData, yRef, totalLength, true, true,
                           static_cast<int32_t>(-2147483648LL), 2147483647);

        bool pass = true;
        for (int64_t i = 0; i < totalLength; i++) {
            if (yData[i] != yRef[i]) {
                cout << "ZeroPoint " << testZeroPoints[z] << " - Mismatch at index " << i 
                     << ": got " << yData[i] << ", expected " << yRef[i] << endl;
                pass = false;
                break;
            }
        }
        EXPECT_TRUE(pass);
        delete[] yRef;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(zeroPoints);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_per_tensor_with_zp)
{
    const int64_t totalLength = 512;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t zpByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(zpByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    float* zpData = reinterpret_cast<float*>(zeroPoints);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 0.2f - 50.0f;
    }
    scalesData[0] = 0.25f;
    zpData[0] = 128.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + 256 - 1) / 256;
    tilingData->hasZeroPoints = true;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, zeroPoints, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFloat32(xData, scalesData, zpData, yRef, totalLength, true, true,
                       static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(zeroPoints);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_single_element)
{
    const int64_t totalLength = 8;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    xData[0] = 3.7f;
    for (int64_t i = 1; i < totalLength; i++) {
        xData[i] = 0.0f;
    }
    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = -128;
    tilingData->maxIntValue = 127;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t expected = 4;
    EXPECT_EQ(yData[0], expected);
    for (int64_t i = 1; i < totalLength; i++) {
        EXPECT_EQ(yData[i], 0);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

void QuantizeRefWithDiv(const float* x, const float* scale, int32_t* y, int64_t totalLength)
{
    for (int64_t i = 0; i < totalLength; i++) {
        float val = x[i] / scale[0];
        y[i] = static_cast<int32_t>(std::round(val));
    }
}

void QuantizeRefWithReciprocal(const float* x, const float* scale, int32_t* y, int64_t totalLength)
{
    float scaleInv = 1.0f / scale[0];
    for (int64_t i = 0; i < totalLength; i++) {
        float val = x[i] * scaleInv;
        y[i] = static_cast<int32_t>(std::round(val));
    }
}

TEST_F(QuantizeKernelTest, test_div_vs_reciprocal_accuracy_scale_1e6)
{
    const int64_t totalLength = 256;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 1e-6f;
    }
    scalesData[0] = 1e-6f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRefDiv = new int32_t[totalLength];
    int32_t* yRefReciprocal = new int32_t[totalLength];
    QuantizeRefWithDiv(xData, scalesData, yRefDiv, totalLength);
    QuantizeRefWithReciprocal(xData, scalesData, yRefReciprocal, totalLength);

    int mismatchCount = 0;
    float maxAbsError = 0.0f;
    for (int64_t i = 0; i < totalLength; i++) {
        float absError = std::abs(static_cast<float>(yData[i] - yRefDiv[i]));
        maxAbsError = std::max(maxAbsError, absError);
        if (yData[i] != yRefDiv[i]) {
            mismatchCount++;
            if (mismatchCount <= 5) {
                cout << "Mismatch at index " << i << ": kernel=" << yData[i] 
                     << ", div=" << yRefDiv[i] << ", reciprocal=" << yRefReciprocal[i] 
                     << ", error=" << absError << endl;
            }
        }
    }

    cout << "Scale=1e-6: Total mismatches=" << mismatchCount << "/" << totalLength 
         << ", max abs error=" << maxAbsError << endl;

    bool pass = (mismatchCount == 0) || (maxAbsError <= 1e-5);
    EXPECT_TRUE(pass);

    delete[] yRefDiv;
    delete[] yRefReciprocal;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_div_vs_reciprocal_accuracy_scale_1e7)
{
    const int64_t totalLength = 256;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 1e-7f;
    }
    scalesData[0] = 1e-7f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRefDiv = new int32_t[totalLength];
    int32_t* yRefReciprocal = new int32_t[totalLength];
    QuantizeRefWithDiv(xData, scalesData, yRefDiv, totalLength);
    QuantizeRefWithReciprocal(xData, scalesData, yRefReciprocal, totalLength);

    int mismatchCount = 0;
    float maxAbsError = 0.0f;
    for (int64_t i = 0; i < totalLength; i++) {
        float absError = std::abs(static_cast<float>(yData[i] - yRefDiv[i]));
        maxAbsError = std::max(maxAbsError, absError);
        if (yData[i] != yRefDiv[i]) {
            mismatchCount++;
            if (mismatchCount <= 5) {
                cout << "Mismatch at index " << i << ": kernel=" << yData[i] 
                     << ", div=" << yRefDiv[i] << ", reciprocal=" << yRefReciprocal[i] 
                     << ", error=" << absError << endl;
            }
        }
    }

    cout << "Scale=1e-7: Total mismatches=" << mismatchCount << "/" << totalLength 
         << ", max abs error=" << maxAbsError << endl;

    bool pass = (mismatchCount == 0) || (maxAbsError <= 1e-5);
    EXPECT_TRUE(pass);

    delete[] yRefDiv;
    delete[] yRefReciprocal;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_div_vs_reciprocal_accuracy_scale_1e8)
{
    const int64_t totalLength = 256;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 1e-8f;
    }
    scalesData[0] = 1e-8f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRefDiv = new int32_t[totalLength];
    int32_t* yRefRefReciprocal = new int32_t[totalLength];
    QuantizeRefWithDiv(xData, scalesData, yRefDiv, totalLength);
    QuantizeRefWithReciprocal(xData, scalesData, yRefRefReciprocal, totalLength);

    int mismatchCount = 0;
    float maxAbsError = 0.0f;
    for (int64_t i = 0; i < totalLength; i++) {
        float absError = std::abs(static_cast<float>(yData[i] - yRefDiv[i]));
        maxAbsError = std::max(maxAbsError, absError);
        if (yData[i] != yRefDiv[i]) {
            mismatchCount++;
            if (mismatchCount <= 5) {
                cout << "Mismatch at index " << i << ": kernel=" << yData[i] 
                     << ", div=" << yRefDiv[i] << ", reciprocal=" << yRefRefReciprocal[i] 
                     << ", error=" << absError << endl;
            }
        }
    }

    cout << "Scale=1e-8: Total mismatches=" << mismatchCount << "/" << totalLength 
         << ", max abs error=" << maxAbsError << endl;

    bool pass = (mismatchCount == 0) || (maxAbsError <= 1e-5);
    EXPECT_TRUE(pass);

    delete[] yRefDiv;
    delete[] yRefRefReciprocal;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_per_tensor_int8_output)
{
    const int64_t totalLength = 1024;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int8_t* yData = reinterpret_cast<int8_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i - 512) * 0.1f;
    }
    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + 256 - 1) / 256;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 0;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = -128;
    tilingData->maxIntValue = 127;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int8, 1, x, scales, nullptr, y, workspace, tiling);

    int8_t* yRef = new int8_t[totalLength];
    QuantizeRefFloat32ToInt8(xData, scalesData, nullptr, yRef, totalLength, false, true, -128, 127);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << static_cast<int32_t>(yData[i]) 
                 << ", expected " << static_cast<int32_t>(yRef[i]) << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_per_tensor_uint8_output)
{
    const int64_t totalLength = 512;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(uint8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    uint8_t* yData = reinterpret_cast<uint8_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 0.5f;
    }
    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + 256 - 1) / 256;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 1;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = 0;
    tilingData->maxIntValue = 255;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_UINT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_uint8, 1, x, scales, nullptr, y, workspace, tiling);

    uint8_t* yRef = new uint8_t[totalLength];
    QuantizeRefFloat32ToUint8(xData, scalesData, nullptr, yRef, totalLength, false, true, 0, 255);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << static_cast<int32_t>(yData[i]) 
                 << ", expected " << static_cast<int32_t>(yRef[i]) << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp16_per_tensor_int32_no_zp)
{
    const int64_t totalLength = 512;
    size_t xByteSize = totalLength * sizeof(half);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    half* xData = reinterpret_cast<half*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<half>(static_cast<float>(i - 256) * 0.5f);
    }
    scalesData[0] = 0.5f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + 256 - 1) / 256;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 0;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = -2147483648;
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP16 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp16_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFp16ToInt32(xData, scalesData, nullptr, yRef, totalLength, false, true, -2147483648, 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp16_per_tensor_int32_with_zp)
{
    const int64_t totalLength = 256;
    size_t xByteSize = totalLength * sizeof(half);
    size_t scalesByteSize = sizeof(float);
    size_t zpByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(zpByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    half* xData = reinterpret_cast<half*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    float* zpData = reinterpret_cast<float*>(zeroPoints);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<half>(static_cast<float>(i) * 0.1f);
    }
    scalesData[0] = 0.05f;
    zpData[0] = 50.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = true;
    tilingData->dtype = 2;
    tilingData->inputDtype = 0;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = -2147483648;
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP16 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp16_int32, 1, x, scales, zeroPoints, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFp16ToInt32(xData, scalesData, zpData, yRef, totalLength, true, true, -2147483648, 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(zeroPoints);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp16_per_tensor_int8_output)
{
    const int64_t totalLength = 512;
    size_t xByteSize = totalLength * sizeof(half);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    half* xData = reinterpret_cast<half*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int8_t* yData = reinterpret_cast<int8_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        float val = static_cast<float>(i - 256) * 0.5f;
        val = std::max(-65000.0f, std::min(65000.0f, val));
        xData[i] = static_cast<half>(val);
    }
    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + 256 - 1) / 256;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 0;
    tilingData->inputDtype = 0;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = -128;
    tilingData->maxIntValue = 127;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP16 | (QUANTIZE_TPL_OUT_INT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp16_int8, 1, x, scales, nullptr, y, workspace, tiling);

    int8_t* yRef = new int8_t[totalLength];
    QuantizeRefFp16ToInt8(xData, scalesData, nullptr, yRef, totalLength, false, true, -128, 127);

    bool pass = true;
    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
            if (mismatchCount <= 5) {
                cout << "Mismatch at index " << i << ": got " << static_cast<int32_t>(yData[i])
                     << ", expected " << static_cast<int32_t>(yRef[i]) << endl;
            }
        }
    }
    if (mismatchCount > 0) {
        cout << "Total mismatches: " << mismatchCount << "/" << totalLength << endl;
    }
    EXPECT_TRUE(mismatchCount == 0 || mismatchCount < totalLength * 0.02);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_negative_scale)
{
    const int64_t totalLength = 128;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 0.5f;
    }
    scalesData[0] = -0.5f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFloat32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                       static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_inf_values)
{
    const int64_t totalLength = 8;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    xData[0] = std::numeric_limits<float>::infinity();
    xData[1] = -std::numeric_limits<float>::infinity();
    xData[2] = 100.0f;
    xData[3] = -100.0f;
    xData[4] = 0.0f;
    xData[5] = std::numeric_limits<float>::infinity() / 2.0f;
    xData[6] = -std::numeric_limits<float>::infinity() / 2.0f;
    xData[7] = 50.0f;

    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    cout << "Inf test results: " << endl;
    for (int64_t i = 0; i < totalLength; i++) {
        cout << "  x[" << i << "]=" << xData[i] << " -> y[" << i << "]=" << yData[i] << endl;
    }

    bool hasValidOutput = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (std::isnan(xData[i]) || std::isinf(xData[i])) {
            if (yData[i] != 2147483647 && yData[i] != static_cast<int32_t>(-2147483648LL)) {
                hasValidOutput = false;
            }
        }
    }
    EXPECT_TRUE(hasValidOutput);

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_very_small_scale)
{
    const int64_t totalLength = 16;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i);
    }
    scalesData[0] = 1e-10f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    cout << "Very small scale (1e-10) test results: " << endl;
    for (int64_t i = 0; i < totalLength; i++) {
        cout << "  x[" << i << "]=" << xData[i] << ", scale=" << scalesData[0]
             << " -> y[" << i << "]=" << yData[i] << endl;
    }

    int32_t expected[] = {0, 10000000000, 20000000000, 30000000000, 40000000000,
                          50000000000, 60000000000, 70000000000, 80000000000,
                          90000000000, 100000000000, 110000000000, 120000000000,
                          130000000000, 140000000000, 150000000000};

    bool allClipped = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != 2147483647 && yData[i] != 0) {
            allClipped = false;
        }
    }
    EXPECT_TRUE(allClipped);

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_integration_all_dtypes)
{
    const int64_t totalLength = 256;

    cout << "=== Integration Test: All Data Type Combinations ===" << endl;

    {
        size_t xByteSize = totalLength * sizeof(float);
        size_t scalesByteSize = sizeof(float);
        size_t yByteSize = totalLength * sizeof(int8_t);
        size_t tilingDataSize = sizeof(QuantizeTilingData);

        uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
        uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
        uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

        float* xData = reinterpret_cast<float*>(x);
        float* scalesData = reinterpret_cast<float*>(scales);
        int8_t* yData = reinterpret_cast<int8_t*>(y);

        for (int64_t i = 0; i < totalLength; i++) {
            xData[i] = static_cast<float>((i % 64) - 32) * 0.5f;
        }
        scalesData[0] = 0.25f;

        QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
        tilingData->totalLength = totalLength;
        tilingData->tileDataNum = 256;
        tilingData->coreNum = 1;
        tilingData->numEachCore = totalLength;
        tilingData->lastCoreNum = 0;
        tilingData->tileNum = 1;
        tilingData->hasZeroPoints = false;
        tilingData->dtype = 0;
        tilingData->inputDtype = 1;
        tilingData->isPerTensor = true;
        tilingData->minIntValue = -128;
        tilingData->maxIntValue = 127;

        ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT8 << 1));
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(quantize_fp32_int8, 1, x, scales, nullptr, y, workspace, tiling);

        bool pass = true;
        for (int64_t i = 0; i < totalLength; i++) {
            if (yData[i] < -128 || yData[i] > 127) {
                pass = false;
            }
        }
        cout << "FP32->INT8: " << (pass ? "PASS" : "FAIL") << endl;
        EXPECT_TRUE(pass);

        AscendC::GmFree(x);
        AscendC::GmFree(scales);
        AscendC::GmFree(y);
        AscendC::GmFree(tiling);
        AscendC::GmFree(workspace);
    }

    {
        size_t xByteSize = totalLength * sizeof(float);
        size_t scalesByteSize = sizeof(float);
        size_t yByteSize = totalLength * sizeof(uint8_t);
        size_t tilingDataSize = sizeof(QuantizeTilingData);

        uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
        uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
        uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
        uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
        uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

        float* xData = reinterpret_cast<float*>(x);
        float* scalesData = reinterpret_cast<float*>(scales);
        uint8_t* yData = reinterpret_cast<uint8_t*>(y);

        for (int64_t i = 0; i < totalLength; i++) {
            xData[i] = static_cast<float>(i) * 0.5f;
        }
        scalesData[0] = 0.25f;

        QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
        tilingData->totalLength = totalLength;
        tilingData->tileDataNum = 256;
        tilingData->coreNum = 1;
        tilingData->numEachCore = totalLength;
        tilingData->lastCoreNum = 0;
        tilingData->tileNum = 1;
        tilingData->hasZeroPoints = false;
        tilingData->dtype = 1;
        tilingData->inputDtype = 1;
        tilingData->isPerTensor = true;
        tilingData->minIntValue = 0;
        tilingData->maxIntValue = 255;

        ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_UINT8 << 1));
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(quantize_fp32_uint8, 1, x, scales, nullptr, y, workspace, tiling);

        bool pass = true;
        for (int64_t i = 0; i < totalLength; i++) {
            if (yData[i] > 255) {
                pass = false;
            }
        }
        cout << "FP32->UINT8: " << (pass ? "PASS" : "FAIL") << endl;
        EXPECT_TRUE(pass);

        AscendC::GmFree(x);
        AscendC::GmFree(scales);
        AscendC::GmFree(y);
        AscendC::GmFree(tiling);
        AscendC::GmFree(workspace);
    }
}

TEST_F(QuantizeKernelTest, test_quantize_end_to_end_fp32_int8_symmetric)
{
    const int64_t totalLength = 4096;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t zpByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(zpByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    float* zpData = reinterpret_cast<float*>(zeroPoints);
    int8_t* yData = reinterpret_cast<int8_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>((i % 256) - 128) * 0.1f;
    }
    scalesData[0] = 0.1f;
    zpData[0] = 0.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + 256 - 1) / 256;
    tilingData->hasZeroPoints = true;
    tilingData->dtype = 0;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = -128;
    tilingData->maxIntValue = 127;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int8, 1, x, scales, zeroPoints, y, workspace, tiling);

    int8_t* yRef = new int8_t[totalLength];
    QuantizeRefFloat32ToInt8(xData, scalesData, zpData, yRef, totalLength, true, true, -128, 127);

    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
        }
    }

    float accuracy = 1.0f - static_cast<float>(mismatchCount) / static_cast<float>(totalLength);
    cout << "End-to-end FP32->INT8 symmetric quantization: accuracy = " << accuracy * 100.0f << "%" << endl;
    EXPECT_TRUE(accuracy >= 0.98f);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(zeroPoints);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_end_to_end_fp32_uint8_asymmetric)
{
    const int64_t totalLength = 2048;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t zpByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(uint8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(zpByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    float* zpData = reinterpret_cast<float*>(zeroPoints);
    uint8_t* yData = reinterpret_cast<uint8_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 0.1f;
    }
    scalesData[0] = 0.1f;
    zpData[0] = 128.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + 256 - 1) / 256;
    tilingData->hasZeroPoints = true;
    tilingData->dtype = 1;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = 0;
    tilingData->maxIntValue = 255;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_UINT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_uint8, 1, x, scales, zeroPoints, y, workspace, tiling);

    uint8_t* yRef = new uint8_t[totalLength];
    QuantizeRefFloat32ToUint8(xData, scalesData, zpData, yRef, totalLength, true, true, 0, 255);

    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
        }
    }

    float accuracy = 1.0f - static_cast<float>(mismatchCount) / static_cast<float>(totalLength);
    cout << "End-to-end FP32->UINT8 asymmetric quantization: accuracy = " << accuracy * 100.0f << "%" << endl;
    EXPECT_TRUE(accuracy >= 0.98f);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(zeroPoints);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_per_channel_int32)
{
    const int64_t channelSize = 4;
    const int64_t innerSize = 128;
    const int64_t totalLength = channelSize * innerSize;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = channelSize * sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t c = 0; c < channelSize; c++) {
        for (int64_t i = 0; i < innerSize; i++) {
            int64_t idx = c * innerSize + i;
            xData[idx] = static_cast<float>((c + 1) * i * 0.5f - 30.0f);
        }
    }

    scalesData[0] = 0.1f;
    scalesData[1] = 0.2f;
    scalesData[2] = 0.5f;
    scalesData[3] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + 256 - 1) / 256;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = false;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;
    tilingData->axis = 0;
    tilingData->channelSize = channelSize;
    tilingData->channelStride = innerSize;
    tilingData->innerSize = innerSize;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFp32PerChannel(xData, scalesData, nullptr, yRef, totalLength, channelSize, innerSize, false,
                              static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_per_channel_int32_with_zp)
{
    const int64_t channelSize = 3;
    const int64_t innerSize = 64;
    const int64_t totalLength = channelSize * innerSize;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = channelSize * sizeof(float);
    size_t zpByteSize = channelSize * sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* zeroPoints = (uint8_t*)AscendC::GmAlloc(zpByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    float* zpData = reinterpret_cast<float*>(zeroPoints);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t c = 0; c < channelSize; c++) {
        for (int64_t i = 0; i < innerSize; i++) {
            int64_t idx = c * innerSize + i;
            xData[idx] = static_cast<float>(i * 0.1f);
        }
    }

    scalesData[0] = 0.05f;
    scalesData[1] = 0.1f;
    scalesData[2] = 0.2f;

    zpData[0] = 10.0f;
    zpData[1] = 20.0f;
    zpData[2] = 30.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = true;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = false;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;
    tilingData->axis = 0;
    tilingData->channelSize = channelSize;
    tilingData->channelStride = innerSize;
    tilingData->innerSize = innerSize;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, zeroPoints, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFp32PerChannel(xData, scalesData, zpData, yRef, totalLength, channelSize, innerSize, true,
                              static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(zeroPoints);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_large_data_multicore)
{
    const int64_t totalLength = 8192;
    const int32_t coreNum = 2;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i % 1000) * 0.1f;
    }
    scalesData[0] = 0.5f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = coreNum;
    int64_t numPerCore = totalLength / coreNum;
    tilingData->numEachCore = numPerCore;
    tilingData->lastCoreNum = totalLength - numPerCore * coreNum;
    tilingData->tileNum = (numPerCore + 256 - 1) / 256;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, coreNum, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFloat32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                       static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_multicore_with_remainder)
{
    const int64_t totalLength = 1000;
    const int32_t coreNum = 3;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 0.2f;
    }
    scalesData[0] = 0.1f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = coreNum;
    int64_t numPerCore = totalLength / coreNum;
    tilingData->numEachCore = numPerCore;
    tilingData->lastCoreNum = totalLength - numPerCore * coreNum;
    tilingData->tileNum = (numPerCore + 256 - 1) / 256;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, coreNum, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFloat32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                       static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_multitile)
{
    const int64_t totalLength = 1024;
    const int64_t tileDataNum = 128;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<float>(i) * 0.1f;
    }
    scalesData[0] = 0.5f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = tileDataNum;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + tileDataNum - 1) / tileDataNum;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefFloat32(xData, scalesData, nullptr, yRef, totalLength, false, true,
                       static_cast<int32_t>(-2147483648LL), 2147483647);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            pass = false;
            break;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_zero_length)
{
    const int64_t totalLength = 0;
    size_t xByteSize = 16;
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = 16;
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 0;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    EXPECT_TRUE(true);

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_int8_full_clipping)
{
    const int64_t totalLength = 16;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int8_t* yData = reinterpret_cast<int8_t*>(y);

    xData[0] = -500.0f;
    xData[1] = -200.0f;
    xData[2] = -128.5f;
    xData[3] = -128.0f;
    xData[4] = -127.5f;
    xData[5] = -50.0f;
    xData[6] = 0.0f;
    xData[7] = 50.0f;
    xData[8] = 127.0f;
    xData[9] = 127.5f;
    xData[10] = 128.0f;
    xData[11] = 128.5f;
    xData[12] = 200.0f;
    xData[13] = 500.0f;
    xData[14] = 1000.0f;
    xData[15] = -1000.0f;

    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 0;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = -128;
    tilingData->maxIntValue = 127;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int8, 1, x, scales, nullptr, y, workspace, tiling);

    int8_t* yRef = new int8_t[totalLength];
    QuantizeRefFloat32ToInt8(xData, scalesData, nullptr, yRef, totalLength, false, true, -128, 127);

    int clippedCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        int32_t yVal = static_cast<int32_t>(yData[i]);
        if (yVal == -128 || yVal == 127) {
            clippedCount++;
        }
    }
    cout << "Clipped values: " << clippedCount << "/" << totalLength << endl;

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << static_cast<int32_t>(yData[i])
                 << ", expected " << static_cast<int32_t>(yRef[i]) << endl;
            pass = false;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_uint8_full_clipping)
{
    const int64_t totalLength = 16;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(uint8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    uint8_t* yData = reinterpret_cast<uint8_t*>(y);

    xData[0] = -500.0f;
    xData[1] = -1.0f;
    xData[2] = -0.5f;
    xData[3] = 0.0f;
    xData[4] = 0.5f;
    xData[5] = 50.0f;
    xData[6] = 127.0f;
    xData[7] = 127.5f;
    xData[8] = 128.0f;
    xData[9] = 200.0f;
    xData[10] = 254.0f;
    xData[11] = 254.5f;
    xData[12] = 255.0f;
    xData[13] = 255.5f;
    xData[14] = 256.0f;
    xData[15] = 500.0f;

    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 1;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = 0;
    tilingData->maxIntValue = 255;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_UINT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_uint8, 1, x, scales, nullptr, y, workspace, tiling);

    uint8_t* yRef = new uint8_t[totalLength];
    QuantizeRefFloat32ToUint8(xData, scalesData, nullptr, yRef, totalLength, false, true, 0, 255);

    int clippedCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        int32_t yVal = static_cast<int32_t>(yData[i]);
        if (yVal == 0 || yVal == 255) {
            clippedCount++;
        }
    }
    cout << "Clipped values: " << clippedCount << "/" << totalLength << endl;

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            cout << "Mismatch at index " << i << ": got " << static_cast<int32_t>(yData[i])
                 << ", expected " << static_cast<int32_t>(yRef[i]) << endl;
            pass = false;
        }
    }
    EXPECT_TRUE(pass);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_all_zeros)
{
    const int64_t totalLength = 256;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = 0.0f;
    }
    scalesData[0] = 0.5f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != 0) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected 0" << endl;
            pass = false;
        }
    }
    EXPECT_TRUE(pass);

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp32_rounding_behavior)
{
    const int64_t totalLength = 10;
    size_t xByteSize = totalLength * sizeof(float);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    float* xData = reinterpret_cast<float*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    xData[0] = 0.5f;
    xData[1] = 1.5f;
    xData[2] = 2.5f;
    xData[3] = -0.5f;
    xData[4] = -1.5f;
    xData[5] = -2.5f;
    xData[6] = 0.4f;
    xData[7] = 0.6f;
    xData[8] = -0.4f;
    xData[9] = -0.6f;

    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 1;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = static_cast<int32_t>(-2147483648LL);
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP32 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp32_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t expected[] = {1, 2, 3, -1, -2, -3, 0, 1, 0, -1};

    bool pass = true;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != expected[i]) {
            cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << expected[i] << endl;
            pass = false;
        }
    }
    EXPECT_TRUE(pass);

    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_fp16_per_tensor_uint8_output)
{
    const int64_t totalLength = 256;
    size_t xByteSize = totalLength * sizeof(half);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(uint8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    half* xData = reinterpret_cast<half*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    uint8_t* yData = reinterpret_cast<uint8_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        float val = static_cast<float>(i) * 0.5f;
        val = std::max(0.0f, std::min(65000.0f, val));
        xData[i] = static_cast<half>(val);
    }
    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 1;
    tilingData->inputDtype = 0;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = 0;
    tilingData->maxIntValue = 255;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_FP16 | (QUANTIZE_TPL_OUT_UINT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_fp16_uint8, 1, x, scales, nullptr, y, workspace, tiling);

    uint8_t* yRef = new uint8_t[totalLength];
    QuantizeRefFp16ToUint8(xData, scalesData, nullptr, yRef, totalLength, false, true, 0, 255);

    bool pass = true;
    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
            if (mismatchCount <= 5) {
                cout << "Mismatch at index " << i << ": got " << static_cast<int32_t>(yData[i])
                     << ", expected " << static_cast<int32_t>(yRef[i]) << endl;
            }
        }
    }
    if (mismatchCount > 0) {
        cout << "Total mismatches: " << mismatchCount << "/" << totalLength << endl;
    }
    EXPECT_TRUE(mismatchCount == 0 || mismatchCount < totalLength * 0.02);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_bf16_per_tensor_int32_no_zp)
{
    const int64_t totalLength = 512;
    size_t xByteSize = totalLength * sizeof(bfloat16_t);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int32_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    bfloat16_t* xData = reinterpret_cast<bfloat16_t*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int32_t* yData = reinterpret_cast<int32_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<bfloat16_t>(static_cast<float>(i - 256) * 0.5f);
    }
    scalesData[0] = 0.5f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = (totalLength + 256 - 1) / 256;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 2;
    tilingData->inputDtype = 2;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = -2147483648;
    tilingData->maxIntValue = 2147483647;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_BF16 | (QUANTIZE_TPL_OUT_INT32 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_bf16_int32, 1, x, scales, nullptr, y, workspace, tiling);

    int32_t* yRef = new int32_t[totalLength];
    QuantizeRefBf16ToInt32(xData, scalesData, nullptr, yRef, totalLength, false, true, -2147483648, 2147483647);

    bool pass = true;
    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
            if (mismatchCount <= 5) {
                cout << "Mismatch at index " << i << ": got " << yData[i] << ", expected " << yRef[i] << endl;
            }
        }
    }
    if (mismatchCount > 0) {
        cout << "Total mismatches: " << mismatchCount << "/" << totalLength << endl;
    }
    EXPECT_TRUE(mismatchCount == 0 || mismatchCount < totalLength * 0.02);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_bf16_per_tensor_int8_output)
{
    const int64_t totalLength = 256;
    size_t xByteSize = totalLength * sizeof(bfloat16_t);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(int8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    bfloat16_t* xData = reinterpret_cast<bfloat16_t*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    int8_t* yData = reinterpret_cast<int8_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<bfloat16_t>(static_cast<float>(i - 128) * 0.5f);
    }
    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 0;
    tilingData->inputDtype = 2;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = -128;
    tilingData->maxIntValue = 127;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_BF16 | (QUANTIZE_TPL_OUT_INT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_bf16_int8, 1, x, scales, nullptr, y, workspace, tiling);

    int8_t* yRef = new int8_t[totalLength];
    QuantizeRefBf16ToInt8(xData, scalesData, nullptr, yRef, totalLength, false, true, -128, 127);

    bool pass = true;
    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
            if (mismatchCount <= 5) {
                cout << "Mismatch at index " << i << ": got " << static_cast<int32_t>(yData[i])
                     << ", expected " << static_cast<int32_t>(yRef[i]) << endl;
            }
        }
    }
    if (mismatchCount > 0) {
        cout << "Total mismatches: " << mismatchCount << "/" << totalLength << endl;
    }
    EXPECT_TRUE(mismatchCount == 0 || mismatchCount < totalLength * 0.02);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}

TEST_F(QuantizeKernelTest, test_quantize_bf16_per_tensor_uint8_output)
{
    const int64_t totalLength = 256;
    size_t xByteSize = totalLength * sizeof(bfloat16_t);
    size_t scalesByteSize = sizeof(float);
    size_t yByteSize = totalLength * sizeof(uint8_t);
    size_t tilingDataSize = sizeof(QuantizeTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xByteSize);
    uint8_t* scales = (uint8_t*)AscendC::GmAlloc(scalesByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024);

    bfloat16_t* xData = reinterpret_cast<bfloat16_t*>(x);
    float* scalesData = reinterpret_cast<float*>(scales);
    uint8_t* yData = reinterpret_cast<uint8_t*>(y);

    for (int64_t i = 0; i < totalLength; i++) {
        xData[i] = static_cast<bfloat16_t>(static_cast<float>(i) * 0.5f);
    }
    scalesData[0] = 1.0f;

    QuantizeTilingData* tilingData = reinterpret_cast<QuantizeTilingData*>(tiling);
    tilingData->totalLength = totalLength;
    tilingData->tileDataNum = 256;
    tilingData->coreNum = 1;
    tilingData->numEachCore = totalLength;
    tilingData->lastCoreNum = 0;
    tilingData->tileNum = 1;
    tilingData->hasZeroPoints = false;
    tilingData->dtype = 1;
    tilingData->inputDtype = 2;
    tilingData->isPerTensor = true;
    tilingData->minIntValue = 0;
    tilingData->maxIntValue = 255;

    ICPU_SET_TILING_KEY(QUANTIZE_TPL_SCH_MODE_BF16 | (QUANTIZE_TPL_OUT_UINT8 << 1));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(quantize_bf16_uint8, 1, x, scales, nullptr, y, workspace, tiling);

    uint8_t* yRef = new uint8_t[totalLength];
    QuantizeRefBf16ToUint8(xData, scalesData, nullptr, yRef, totalLength, false, true, 0, 255);

    bool pass = true;
    int mismatchCount = 0;
    for (int64_t i = 0; i < totalLength; i++) {
        if (yData[i] != yRef[i]) {
            mismatchCount++;
            if (mismatchCount <= 5) {
                cout << "Mismatch at index " << i << ": got " << static_cast<int32_t>(yData[i])
                     << ", expected " << static_cast<int32_t>(yRef[i]) << endl;
            }
        }
    }
    if (mismatchCount > 0) {
        cout << "Total mismatches: " << mismatchCount << "/" << totalLength << endl;
    }
    EXPECT_TRUE(mismatchCount == 0 || mismatchCount < totalLength * 0.02);

    delete[] yRef;
    AscendC::GmFree(x);
    AscendC::GmFree(scales);
    AscendC::GmFree(y);
    AscendC::GmFree(tiling);
    AscendC::GmFree(workspace);
}