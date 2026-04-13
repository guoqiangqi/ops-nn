/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_aclnn_fast_gelu_v2.cpp
 * @brief FastGeluV2 ACLNN 调用示例
 *
 * 演示如何通过 ACLNN 两段式接口调用 FastGeluV2 自定义算子：
 *   1. 初始化 ACL 运行时环境
 *   2. 创建输入/输出 aclTensor 和标量参数
 *   3. 调用 aclnnFastGeluV2GetWorkspaceSize 获取 workspace 大小
 *   4. 申请 workspace 内存
 *   5. 调用 aclnnFastGeluV2 执行计算
 *   6. 同步等待完成，读取结果
 *   7. 释放资源
 *
 * 公式: FastGeluV2(x) = x * (sgn(x) * [(a/2) * (clip(|x|, max=-b) + b)^2 + 0.5] + 0.5)
 *   其中 sgn(x) = (x + 1e-12) / |x + 1e-12|
 *        clip(val, max=threshold) = min(val, threshold)
 *
 * 编译运行:
 *   cd examples && bash run.sh --eager
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdint>

#include "acl/acl.h"
#include "aclnn_fast_gelu_v2.h"

// ============================================================================
// Macros and Constants
// ============================================================================

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(fmt, ...) printf(fmt "\n", ##__VA_ARGS__)

// ============================================================================
// Helper: Compute strides from shape
// ============================================================================

std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    return strides;
}

// ============================================================================
// Helper: Get total number of elements
// ============================================================================

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t size = 1;
    for (auto dim : shape) size *= dim;
    return size;
}

// ============================================================================
// Helper: Create aclTensor from host float data
// ============================================================================

int CreateAclTensor(const std::vector<float>& hostData,
                    const std::vector<int64_t>& shape,
                    void** deviceAddr,
                    aclDataType dataType,
                    aclTensor** tensor) {
    size_t byteSize = hostData.size() * sizeof(float);
    auto ret = aclrtMalloc(deviceAddr, byteSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclrtMemcpy(*deviceAddr, byteSize, hostData.data(), byteSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    auto strides = ComputeStrides(shape);
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(),
                              0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return ACL_SUCCESS;
}

// ============================================================================
// CPU Golden Reference
// ============================================================================

void ComputeGolden(const float* x, float* output, size_t size, float a, float b) {
    const double eps = 1e-12;
    for (size_t i = 0; i < size; ++i) {
        double xd = static_cast<double>(x[i]);
        double x_eps = xd + eps;
        double sgn_x = x_eps / std::abs(x_eps);
        double abs_x = std::abs(xd);
        double neg_b = static_cast<double>(-b);
        double clipped = std::min(abs_x, neg_b);
        double shifted = clipped + static_cast<double>(b);
        double squared = shifted * shifted;
        double scaled = (static_cast<double>(a) / 2.0) * squared + 0.5;
        double inner = sgn_x * scaled + 0.5;
        output[i] = static_cast<float>(xd * inner);
    }
}

// ============================================================================
// Main Example
// ============================================================================

int main() {
    LOG_PRINT("========================================");
    LOG_PRINT("FastGeluV2 ACLNN Eager Example");
    LOG_PRINT("========================================");

    // ---- 1. Initialize ACL runtime ----
    aclInit(nullptr);
    int32_t deviceId = 0;
    aclrtSetDevice(deviceId);
    aclrtStream stream;
    aclrtCreateStream(&stream);
    LOG_PRINT("[INFO] ACL runtime initialized, device=%d", deviceId);

    // ---- 2. Prepare input data ----
    std::vector<int64_t> shape = {2, 4};
    int64_t totalSize = GetShapeSize(shape);
    std::vector<float> inputData = {
        -2.0f, -1.0f, -0.5f, 0.0f,
         0.5f,  1.0f,  1.5f, 2.0f
    };

    // Scalar parameters
    double a = -0.5;
    double b = -0.7978845608;

    LOG_PRINT("[INFO] Input shape: [2, 4], a=%.10f, b=%.10f", a, b);
    LOG_PRINT("[INFO] Input data:");
    for (int64_t i = 0; i < totalSize; ++i) {
        printf("  x[%ld] = %8.4f\n", static_cast<long>(i), inputData[i]);
    }

    // ---- 3. Create input/output aclTensors ----
    void* xDevAddr = nullptr;
    void* outDevAddr = nullptr;
    aclTensor* xTensor = nullptr;
    aclTensor* outTensor = nullptr;

    // Create input tensor
    auto ret = CreateAclTensor(inputData, shape, &xDevAddr, ACL_FLOAT, &xTensor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[ERROR] Failed to create input tensor: %d", ret);
        return 1;
    }

    // Create output tensor (allocate device memory of same size)
    std::vector<float> outputData(totalSize, 0.0f);
    ret = CreateAclTensor(outputData, shape, &outDevAddr, ACL_FLOAT, &outTensor);
    if (ret != ACL_SUCCESS) {
        LOG_PRINT("[ERROR] Failed to create output tensor: %d", ret);
        return 1;
    }

    // ---- 4. Call aclnnFastGeluV2GetWorkspaceSize (Phase 1) ----
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto aclRet = aclnnFastGeluV2GetWorkspaceSize(xTensor, a, b, outTensor,
                                                   &workspaceSize, &executor);
    if (aclRet != ACL_SUCCESS) {
        LOG_PRINT("[ERROR] aclnnFastGeluV2GetWorkspaceSize failed: %d", aclRet);
        return 1;
    }
    LOG_PRINT("[INFO] Workspace size: %lu bytes", workspaceSize);

    // ---- 5. Allocate workspace and execute (Phase 2) ----
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    aclRet = aclnnFastGeluV2(workspace, workspaceSize, executor, stream);
    if (aclRet != ACL_SUCCESS) {
        LOG_PRINT("[ERROR] aclnnFastGeluV2 execution failed: %d", aclRet);
        return 1;
    }

    // ---- 6. Synchronize and read back results ----
    aclrtSynchronizeStream(stream);

    std::vector<float> npuOutput(totalSize, 0.0f);
    aclrtMemcpy(npuOutput.data(), totalSize * sizeof(float),
                outDevAddr, totalSize * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);

    // ---- 7. Compute CPU golden and compare ----
    std::vector<float> golden(totalSize, 0.0f);
    ComputeGolden(inputData.data(), golden.data(), totalSize, static_cast<float>(a), static_cast<float>(b));

    LOG_PRINT("\n[INFO] Results:");
    LOG_PRINT("%-8s  %-12s  %-12s  %-12s  %-8s", "Index", "Input", "NPU Output", "Golden", "Status");
    LOG_PRINT("------   ----------   ----------   ----------   ------");

    bool allPass = true;
    const double rtol = 1e-3, atol = 1e-3;
    for (int64_t i = 0; i < totalSize; ++i) {
        double diff = std::abs(static_cast<double>(golden[i]) - static_cast<double>(npuOutput[i]));
        double tolerance = atol + rtol * std::abs(static_cast<double>(golden[i]));
        bool match = (diff <= tolerance);
        if (!match) allPass = false;
        printf("  [%ld]    %8.4f      %8.4f      %8.4f      %s\n",
               static_cast<long>(i), inputData[i], npuOutput[i], golden[i],
               match ? "PASS" : "FAIL");
    }

    LOG_PRINT("\n========================================");
    LOG_PRINT("Result: %s", allPass ? "ALL PASS" : "FAILED");
    LOG_PRINT("========================================");

    // ---- 8. Cleanup ----
    if (workspace) aclrtFree(workspace);
    aclDestroyTensor(xTensor);
    aclDestroyTensor(outTensor);
    if (xDevAddr) aclrtFree(xDevAddr);
    if (outDevAddr) aclrtFree(outDevAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    LOG_PRINT("[INFO] Resources released. Done.");

    return allPass ? 0 : 1;
}
