/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_perf_aclnn_situ_mx_quant.cpp
 * \brief SituMxQuant 性能测试，用于 msprof 性能采集
 */

#include <iostream>
#include <vector>
#include <cstdint>
#include <cstring>
#include <random>
#include "acl/acl.h"
#include "aclnnop/aclnn_situ_mx_quant.h"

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

uint16_t FloatToBf16(float val)
{
    uint32_t bits;
    std::memcpy(&bits, &val, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1;
    uint32_t roundingBias = 0x7FFF + lsb;
    bits += roundingBias;
    return static_cast<uint16_t>(bits >> 16);
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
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
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

struct PerfConfig {
    int64_t rowNum;
    int64_t colNum;  // 2H
    float beta;
    float linearBeta;
    bool activateLeft;
    int64_t dstType;  // 36=E4M3FN, 35=E5M2
    const char* desc;
};

int RunPerfTest(int32_t deviceId, aclrtStream stream, const PerfConfig& cfg,
                int warmupIters, int measureIters)
{
    int64_t outputColNum = cfg.colNum / 2;
    int64_t blockSize = 32;
    int64_t alignNum = 2;
    int64_t scaleAxis = (outputColNum + alignNum * blockSize - 1) / (alignNum * blockSize);

    std::vector<int64_t> xShape = {cfg.rowNum, cfg.colNum};
    std::vector<int64_t> yShape = {cfg.rowNum, outputColNum};
    std::vector<int64_t> mxscaleShape = {cfg.rowNum, scaleAxis, 2};

    auto xSize = GetShapeSize(xShape);
    auto ySize = GetShapeSize(yShape);
    auto mxscaleSize = GetShapeSize(mxscaleShape);

    // 生成随机 BF16 输入
    std::vector<uint16_t> xHostData(xSize);
    std::mt19937 gen(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int64_t i = 0; i < xSize; i++) {
        xHostData[i] = FloatToBf16(dist(gen));
    }

    std::vector<uint8_t> yHostData(ySize, 0);
    std::vector<uint8_t> mxscaleHostData(mxscaleSize, 0);

    void* xDeviceAddr = nullptr;
    void* yDeviceAddr = nullptr;
    void* mxscaleDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* y = nullptr;
    aclTensor* mxscale = nullptr;

    auto ret = CreateAclTensor(xHostData, xShape, &xDeviceAddr, aclDataType::ACL_BF16, &x);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(yHostData, yShape, &yDeviceAddr,
                          (cfg.dstType == 35) ? aclDataType::ACL_FLOAT8_E5M2 : aclDataType::ACL_FLOAT8_E4M3FN, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(mxscaleHostData, mxscaleShape, &mxscaleDeviceAddr,
                          aclDataType::ACL_FLOAT8_E8M0, &mxscale);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // Get workspace
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnSituMxQuantGetWorkspaceSize(
        x, cfg.beta, cfg.linearBeta, cfg.activateLeft,
        -1, cfg.dstType, y, mxscale, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    LOG_PRINT("  Workspace size: %lu bytes\n", workspaceSize);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("workspace alloc failed\n"); return ret);
    }

    // Warmup
    LOG_PRINT("  Warmup (%d iters)...\n", warmupIters);
    for (int i = 0; i < warmupIters; i++) {
        ret = aclnnSituMxQuant(workspaceAddr, workspaceSize, executor, stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("warmup failed. ERROR: %d\n", ret); return ret);
    }
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("warmup sync failed\n"); return ret);
    LOG_PRINT("  Warmup done.\n");

    // Measure with ACL events
    aclrtEvent startEvent = nullptr;
    aclrtEvent endEvent = nullptr;
    aclrtCreateEvent(&startEvent);
    aclrtCreateEvent(&endEvent);

    LOG_PRINT("  Measuring (%d iters)...\n", measureIters);
    std::vector<float> latencies;
    for (int i = 0; i < measureIters; i++) {
        aclrtRecordEvent(startEvent, stream);
        ret = aclnnSituMxQuant(workspaceAddr, workspaceSize, executor, stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnSituMxQuant failed. ERROR: %d\n", ret); return ret);
        aclrtRecordEvent(endEvent, stream);
        aclrtSynchronizeEvent(endEvent);
        float elapsedTime = 0.0f;
        aclrtEventElapsedTime(&elapsedTime, startEvent, endEvent);
        latencies.push_back(elapsedTime);
    }

    float sumLat = 0.0f, minLat = latencies[0], maxLat = latencies[0];
    for (auto lat : latencies) {
        sumLat += lat;
        minLat = std::min(minLat, lat);
        maxLat = std::max(maxLat, lat);
    }
    float meanLat = sumLat / measureIters;

    double inputBytes = static_cast<double>(xSize) * 2.0;  // BF16
    double outputBytes = static_cast<double>(ySize) * 1.0 + static_cast<double>(mxscaleSize) * 1.0;

    LOG_PRINT("\n  === [%s] ===\n", cfg.desc);
    LOG_PRINT("  Shape: (%ld, %ld) BF16 -> (%ld) FP8 + scale\n",
              cfg.rowNum, cfg.colNum, outputColNum);
    LOG_PRINT("  beta=%.1f, linear_beta=%.1f, activate_left=%d, dst_type=%ld\n",
              cfg.beta, cfg.linearBeta, cfg.activateLeft, cfg.dstType);
    LOG_PRINT("  Mean latency: %.3f ms (%.1f us)\n", meanLat, meanLat * 1000.0f);
    LOG_PRINT("  Min  latency: %.3f ms (%.1f us)\n", minLat, minLat * 1000.0f);
    LOG_PRINT("  Max  latency: %.3f ms (%.1f us)\n", maxLat, maxLat * 1000.0f);
    LOG_PRINT("  Throughput (input): %.2f GB/s (%.2f MB)\n",
              inputBytes / (meanLat * 1e6), inputBytes / (1024.0 * 1024.0));

    // Cleanup
    aclrtDestroyEvent(startEvent);
    aclrtDestroyEvent(endEvent);
    aclDestroyTensor(x);
    aclDestroyTensor(y);
    aclDestroyTensor(mxscale);
    aclrtFree(xDeviceAddr);
    aclrtFree(yDeviceAddr);
    aclrtFree(mxscaleDeviceAddr);
    if (workspaceSize > 0) aclrtFree(workspaceAddr);

    return 0;
}

int main()
{
    LOG_PRINT("=== SituMxQuant Performance Test (msprof) ===\n");

    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);

    const int WARMUP = 5;
    const int MEASURE = 20;

    // K3 网络典型 shape: 896 rows, 6144 cols (2N=6144, N=3072)
    std::vector<PerfConfig> configs = {
        {896,  6144, 4.0f, 25.0f, true, 36, "K3 routed 896x6144 E4M3FN"},
    };

    for (const auto& cfg : configs) {
        LOG_PRINT("\n--- Running: %s ---\n", cfg.desc);
        RunPerfTest(deviceId, stream, cfg, WARMUP, MEASURE);
    }

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    LOG_PRINT("\n=== All performance tests completed ===\n");
    return 0;
}
