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
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file test_aclnn_in_training_reduce_v2.cpp
 * \brief End-to-end aclnn invocation example for InTrainingReduceV2.
 *
 * Builds shape (2, 3, 4, 4) fp32 input, calls aclnnInTrainingReduceV2, prints
 * sum and square_sum (each shape (2, 3, 1, 1)), and compares against a CPU
 * reference summed over the (H, W) plane per (n, c).
 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "aclnn_in_training_reduce_v2.h"

using DataType = float;

#define CHECK_RET(cond, return_expr)  \
    do {                              \
        if (!(cond)) {                \
            return_expr;              \
        }                             \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

static int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto d : shape) { size *= d; }
    return size;
}

static int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed: %d\n", ret); return ret);
    return 0;
}

template <typename T>
static int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape,
                            void** deviceAddr, aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D failed: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init failed: %d\n", ret); return ret);

    // Input x: shape (N=2, C=3, H=4, W=4), fp32, deterministic pattern.
    const int64_t N = 2, C = 3, H = 4, W = 4;
    std::vector<int64_t> xShape = {N, C, H, W};
    std::vector<int64_t> outShape = {N, C, 1, 1};
    int64_t xSize = GetShapeSize(xShape);
    int64_t outSize = GetShapeSize(outShape);

    std::vector<DataType> xHost(xSize);
    for (int64_t i = 0; i < xSize; ++i) {
        xHost[i] = static_cast<DataType>((i % 17) - 8) * 0.125f;
    }
    std::vector<DataType> sumHost(outSize, 0);
    std::vector<DataType> sqsumHost(outSize, 0);

    aclTensor* xTensor = nullptr;
    aclTensor* sumTensor = nullptr;
    aclTensor* sqsumTensor = nullptr;
    void* xDev = nullptr;
    void* sumDev = nullptr;
    void* sqsumDev = nullptr;

    ret = CreateAclTensor(xHost, xShape, &xDev, aclDataType::ACL_FLOAT, &xTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sumHost, outShape, &sumDev, aclDataType::ACL_FLOAT, &sumTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(sqsumHost, outShape, &sqsumDev, aclDataType::ACL_FLOAT, &sqsumTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnInTrainingReduceV2GetWorkspaceSize(xTensor, sumTensor, sqsumTensor,
                                                   &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnInTrainingReduceV2GetWorkspaceSize failed: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("workspace alloc failed: %d\n", ret); return ret);
    }
    ret = aclnnInTrainingReduceV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnInTrainingReduceV2 failed: %d\n", ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Synchronize failed: %d\n", ret); return ret);

    std::vector<DataType> sumOut(outSize);
    std::vector<DataType> sqsumOut(outSize);
    aclrtMemcpy(sumOut.data(), outSize * sizeof(DataType), sumDev,
                outSize * sizeof(DataType), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(sqsumOut.data(), outSize * sizeof(DataType), sqsumDev,
                outSize * sizeof(DataType), ACL_MEMCPY_DEVICE_TO_HOST);

    // CPU reference: per-(n,c) sum / square_sum over (H,W).
    std::vector<DataType> sumRef(outSize, 0);
    std::vector<DataType> sqsumRef(outSize, 0);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            double s = 0;
            double sq = 0;
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t w = 0; w < W; ++w) {
                    double v = xHost[((n * C + c) * H + h) * W + w];
                    s += v;
                    sq += v * v;
                }
            }
            sumRef[n * C + c] = static_cast<DataType>(s);
            sqsumRef[n * C + c] = static_cast<DataType>(sq);
        }
    }

    DataType maxErrSum = 0;
    DataType maxErrSq = 0;
    for (int64_t i = 0; i < outSize; ++i) {
        maxErrSum = std::max(maxErrSum, std::fabs(sumOut[i] - sumRef[i]));
        maxErrSq = std::max(maxErrSq, std::fabs(sqsumOut[i] - sqsumRef[i]));
    }
    LOG_PRINT("=== InTrainingReduceV2 aclnn test ===\n");
    LOG_PRINT("input shape: (2,3,4,4), output shape: (2,3,1,1), fp32\n");
    for (int64_t i = 0; i < outSize; ++i) {
        LOG_PRINT("  [%ld] sum=%.6f (ref %.6f), square_sum=%.6f (ref %.6f)\n",
                  static_cast<long>(i), sumOut[i], sumRef[i], sqsumOut[i], sqsumRef[i]);
    }
    LOG_PRINT("max_err: sum=%.3e, square_sum=%.3e\n", maxErrSum, maxErrSq);
    bool pass = (maxErrSum < 1e-4f) && (maxErrSq < 1e-4f);
    LOG_PRINT("status: %s\n", pass ? "PASSED" : "FAILED");

    aclDestroyTensor(xTensor);
    aclDestroyTensor(sumTensor);
    aclDestroyTensor(sqsumTensor);
    aclrtFree(xDev);
    aclrtFree(sumDev);
    aclrtFree(sqsumDev);
    if (workspaceSize > 0) { aclrtFree(workspaceAddr); }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return pass ? 0 : 1;
}
