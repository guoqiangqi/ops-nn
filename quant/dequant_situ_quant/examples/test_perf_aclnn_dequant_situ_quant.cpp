/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_perf_aclnn_dequant_situ_quant.cpp
 * \brief DequantSituQuant BF16 性能测试，用于 msprof 性能采集
 */

#include <iostream>
#include <vector>
#include <cstdint>
#include <cstring>
#include <random>
#include "acl/acl.h"
#include "aclnnop/aclnn_dequant_situ_quant.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...) \
    do {                        \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

// 将 float 转换为 bf16 (uint16_t 存储)
uint16_t FloatToBf16(float val)
{
    uint32_t bits;
    std::memcpy(&bits, &val, sizeof(float));
    // round to nearest even
    uint16_t bf16 = static_cast<uint16_t>(bits >> 16);
    uint32_t lsb = (bits >> 15) & 1;
    uint32_t roundingBias = (bits & 0x7FFF) + lsb;
    if (roundingBias > 0x8000) {
        bf16 += 1;
    }
    return bf16;
}

int CreateAclTensorBf16(const std::vector<uint16_t>& hostData, const std::vector<int64_t>& shape,
                        void** deviceAddr, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(uint16_t);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_BF16, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int CreateAclTensorInt8(const std::vector<int8_t>& hostData, const std::vector<int64_t>& shape,
                        void** deviceAddr, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(int8_t);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    if (!hostData.empty()) {
        ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    }

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_INT8, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int CreateAclTensorFloat(const std::vector<float>& hostData, const std::vector<int64_t>& shape,
                         void** deviceAddr, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(float);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    if (!hostData.empty()) {
        ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    }

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_FLOAT, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 性能测试参数: BF16, shape (896, 6144)
    const int64_t M = 896;
    const int64_t WIDTH = 6144;
    const int64_t OUT_WIDTH = WIDTH / 2;  // 3072
    const double beta = 4.0;
    const double linearBeta = 25.0;
    const bool activateLeft = true;
    const int WARMUP_ITERS = 5;
    const int MEASURE_ITERS = 20;

    LOG_PRINT("=== DequantSituQuant Performance Test (msprof) ===\n");
    LOG_PRINT("Input: BF16, shape = {%ld, %ld}\n", M, WIDTH);
    LOG_PRINT("Output y: INT8, shape = {%ld, %ld}\n", M, OUT_WIDTH);
    LOG_PRINT("Output scale: FLOAT, shape = {%ld}\n", M);
    LOG_PRINT("beta=%.1f, linear_beta=%.1f, activate_left=%d, quant_mode=dynamic\n",
              beta, linearBeta, activateLeft);
    LOG_PRINT("Warmup: %d iters, Measure: %d iters\n\n", WARMUP_ITERS, MEASURE_ITERS);

    // 初始化 ACL
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);

    // 输入 x: BF16, shape {896, 6144}
    std::vector<int64_t> xShape = {M, WIDTH};
    auto xSize = GetShapeSize(xShape);
    std::vector<uint16_t> xHostData(xSize);
    std::mt19937 gen(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int64_t i = 0; i < xSize; i++) {
        xHostData[i] = FloatToBf16(dist(gen));
    }

    void* xDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    ret = CreateAclTensorBf16(xHostData, xShape, &xDeviceAddr, &x);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create x tensor failed\n"); return ret);

    // 输出 y: INT8, shape {896, 3072}
    std::vector<int64_t> yShape = {M, OUT_WIDTH};
    auto ySize = GetShapeSize(yShape);
    std::vector<int8_t> yHostData(ySize, 0);
    void* yDeviceAddr = nullptr;
    aclTensor* y = nullptr;
    ret = CreateAclTensorInt8(yHostData, yShape, &yDeviceAddr, &y);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create y tensor failed\n"); return ret);

    // 输出 scale: FLOAT, shape {896}
    std::vector<int64_t> yScaleShape = {M};
    auto yScaleSize = GetShapeSize(yScaleShape);
    std::vector<float> yScaleHostData(yScaleSize, 0.0f);
    void* yScaleDeviceAddr = nullptr;
    aclTensor* yScaleOut = nullptr;
    ret = CreateAclTensorFloat(yScaleHostData, yScaleShape, &yScaleDeviceAddr, &yScaleOut);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create scale tensor failed\n"); return ret);

    // 预计算 workspace
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnDequantSituQuantGetWorkspaceSize(
        x, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        beta, linearBeta, activateLeft, const_cast<char*>("dynamic"),
        y, yScaleOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("Workspace size: %lu bytes\n\n", workspaceSize);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // Warmup
    LOG_PRINT("Warmup (%d iters)...\n", WARMUP_ITERS);
    for (int i = 0; i < WARMUP_ITERS; i++) {
        ret = aclnnDequantSituQuant(workspaceAddr, workspaceSize, executor, stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Warmup aclnnDequantSituQuant failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Warmup sync failed. ERROR: %d\n", ret); return ret);
    LOG_PRINT("Warmup done.\n\n");

    // 性能测试: 使用 ACL event 计时
    aclrtEvent startEvent = nullptr;
    aclrtEvent endEvent = nullptr;
    ret = aclrtCreateEvent(&startEvent);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create start event failed\n"); return ret);
    ret = aclrtCreateEvent(&endEvent);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("create end event failed\n"); return ret);

    LOG_PRINT("Measuring (%d iters)...\n", MEASURE_ITERS);
    std::vector<float> latencies;
    for (int i = 0; i < MEASURE_ITERS; i++) {
        ret = aclrtRecordEvent(startEvent, stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("record start failed\n"); return ret);

        ret = aclnnDequantSituQuant(workspaceAddr, workspaceSize, executor, stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnDequantSituQuant failed. ERROR: %d\n", ret); return ret);

        ret = aclrtRecordEvent(endEvent, stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("record end failed\n"); return ret);
        ret = aclrtSynchronizeEvent(endEvent);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("sync end event failed\n"); return ret);

        float elapsedTime = 0.0f;
        ret = aclrtEventElapsedTime(&elapsedTime, startEvent, endEvent);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("get elapsed time failed\n"); return ret);
        latencies.push_back(elapsedTime);  // ms
    }

    // 统计
    float sumLat = 0.0f, minLat = latencies[0], maxLat = latencies[0];
    for (auto lat : latencies) {
        sumLat += lat;
        minLat = std::min(minLat, lat);
        maxLat = std::max(maxLat, lat);
    }
    float meanLat = sumLat / MEASURE_ITERS;

    LOG_PRINT("\n=== Performance Results ===\n");
    LOG_PRINT("Shape: (%ld, %ld), dtype: BF16\n", M, WIDTH);
    LOG_PRINT("Mean latency: %.3f ms (%.1f us)\n", meanLat, meanLat * 1000.0f);
    LOG_PRINT("Min  latency: %.3f ms (%.1f us)\n", minLat, minLat * 1000.0f);
    LOG_PRINT("Max  latency: %.3f ms (%.1f us)\n", maxLat, maxLat * 1000.0f);
    LOG_PRINT("Throughput: %.2f GB/s (input: %.2f MB)\n",
              (M * WIDTH * 2.0) / (meanLat * 1e6), (M * WIDTH * 2.0) / (1024.0 * 1024.0));

    // 清理
    aclrtDestroyEvent(startEvent);
    aclrtDestroyEvent(endEvent);
    aclDestroyTensor(x);
    aclDestroyTensor(y);
    aclDestroyTensor(yScaleOut);
    aclrtFree(xDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(yScaleDeviceAddr);
    if (workspaceSize > 0) aclrtFree(workspaceAddr);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    LOG_PRINT("\nPerformance test completed.\n");
    return 0;
}
