/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include "acl/acl.h"
#include "aclnnop/aclnn_add_rms_norm_mxfp8_quant.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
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

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

// Convert float to bf16 (truncate lower 16 bits)
uint16_t FloatToBf16(float val)
{
    uint32_t bits;
    std::memcpy(&bits, &val, sizeof(float));
    return static_cast<uint16_t>(bits >> 16);
}

// Convert bf16 to float
float Bf16ToFloat(uint16_t val)
{
    uint32_t bits = static_cast<uint32_t>(val) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(float));
    return result;
}

// Decode fp8_e4m3fn to float for display
float Fp8E4m3ToFloat(uint8_t val)
{
    uint8_t sign = (val >> 7) & 1;
    uint8_t exp = (val >> 3) & 0xF;
    uint8_t mant = val & 0x7;
    float result;
    if (exp == 0) {
        result = std::ldexp(static_cast<float>(mant), -9);  // subnormal: mant * 2^(-6-3)
    } else if (exp == 15 && mant == 7) {
        result = std::numeric_limits<float>::quiet_NaN();     // NaN
    } else {
        result = std::ldexp(1.0f + mant / 8.0f, exp - 7);    // normal: (1 + mant/8) * 2^(exp-7)
    }
    return sign ? -result : result;
}

int CreateAclTensorWithBytes(
    const void* hostData, int64_t dataBytes, const std::vector<int64_t>& shape,
    void** deviceAddr, aclDataType dataType, aclTensor** tensor)
{
    auto ret = aclrtMalloc(deviceAddr, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(*deviceAddr, dataBytes, hostData, dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
        shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. Device/stream initialization
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. Define shapes
    // Use [2, 64] shape (small, fits in UB for full-load mode)
    const int64_t batch = 2;
    const int64_t hiddenSize = 64;
    const int64_t scaleSize = (hiddenSize + 31) / 32;  // ceil(64/32) = 2
    const int64_t scaleAlign = (scaleSize + 1) / 2 * 2; // ceil_align(2, 2) = 2

    std::vector<int64_t> xShape = {batch, hiddenSize};
    std::vector<int64_t> gammaShape = {hiddenSize};
    std::vector<int64_t> yShape = {batch, hiddenSize};
    std::vector<int64_t> yScaleShape = {batch, scaleAlign};
    std::vector<int64_t> xOutShape = {batch, hiddenSize};

    int64_t totalElements = batch * hiddenSize;
    int64_t totalScaleElements = batch * scaleAlign;

    // 3. Generate bf16 input data
    // x1: values from -1.0 to 1.0
    std::vector<uint16_t> x1Host(totalElements);
    for (int64_t i = 0; i < totalElements; i++) {
        float val = -1.0f + 2.0f * i / (totalElements - 1);
        x1Host[i] = FloatToBf16(val);
    }

    // x2 (residual): small values around 0
    std::vector<uint16_t> x2Host(totalElements);
    for (int64_t i = 0; i < totalElements; i++) {
        float val = 0.1f * sinf(static_cast<float>(i));
        x2Host[i] = FloatToBf16(val);
    }

    // gamma: values around 1.0
    std::vector<uint16_t> gammaHost(hiddenSize);
    for (int64_t i = 0; i < hiddenSize; i++) {
        float val = 0.8f + 0.4f * i / (hiddenSize - 1);
        gammaHost[i] = FloatToBf16(val);
    }

    // Output buffers (zeroed)
    std::vector<uint8_t> yHost(totalElements, 0);          // fp8_e4m3fn, 1 byte each
    std::vector<uint8_t> yScaleHost(totalScaleElements, 0); // float8_e8m0, 1 byte each
    std::vector<uint16_t> xOutHost(totalElements, 0);       // bf16, 2 bytes each

    float epsilon = 1e-6f;
    int64_t dstType = 36;  // ge::DT_FLOAT8_E4M3FN = 36 (see c_types.h: C_DT_FLOAT8_E4M3FN)

    // 4. Create aclTensors
    void* x1Dev = nullptr;
    void* x2Dev = nullptr;
    void* gammaDev = nullptr;
    void* yDev = nullptr;
    void* yScaleDev = nullptr;
    void* xOutDev = nullptr;
    aclTensor* x1Tensor = nullptr;
    aclTensor* x2Tensor = nullptr;
    aclTensor* gammaTensor = nullptr;
    aclTensor* yTensor = nullptr;
    aclTensor* yScaleTensor = nullptr;
    aclTensor* xOutTensor = nullptr;

    ret = CreateAclTensorWithBytes(x1Host.data(), totalElements * sizeof(uint16_t),
        xShape, &x1Dev, aclDataType::ACL_BF16, &x1Tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorWithBytes(x2Host.data(), totalElements * sizeof(uint16_t),
        xShape, &x2Dev, aclDataType::ACL_BF16, &x2Tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorWithBytes(gammaHost.data(), hiddenSize * sizeof(uint16_t),
        gammaShape, &gammaDev, aclDataType::ACL_BF16, &gammaTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorWithBytes(yHost.data(), totalElements * sizeof(uint8_t),
        yShape, &yDev, static_cast<aclDataType>(ACL_FLOAT8_E4M3FN), &yTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorWithBytes(yScaleHost.data(), totalScaleElements * sizeof(uint8_t),
        yScaleShape, &yScaleDev, static_cast<aclDataType>(ACL_FLOAT8_E8M0), &yScaleTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensorWithBytes(xOutHost.data(), totalElements * sizeof(uint16_t),
        xOutShape, &xOutDev, aclDataType::ACL_BF16, &xOutTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 5. Verify tensors before calling operator
    LOG_PRINT("\n--- Tensor Creation Verification ---\n");
    LOG_PRINT("x1Tensor=%p, x2Tensor=%p, gammaTensor=%p\n",
        (void*)x1Tensor, (void*)x2Tensor, (void*)gammaTensor);
    LOG_PRINT("yTensor=%p, yScaleTensor=%p, xOutTensor=%p\n",
        (void*)yTensor, (void*)yScaleTensor, (void*)xOutTensor);
    LOG_PRINT("epsilon=%f, dstType=%ld\n", epsilon, dstType);

    // 5. Call operator
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
    ret = aclnnAddRmsNormMxfp8QuantGetWorkspaceSize(
        x1Tensor, x2Tensor, gammaTensor, epsilon, dstType,
        yTensor, yScaleTensor, xOutTensor,
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnAddRmsNormMxfp8QuantGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    ret = aclnnAddRmsNormMxfp8Quant(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
        LOG_PRINT("aclnnAddRmsNormMxfp8Quant failed. ERROR: %d\n", ret); return ret);

    // 6. Synchronize
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 7. Copy results back to host
    ret = aclrtMemcpy(yHost.data(), totalElements * sizeof(uint8_t),
        yDev, totalElements * sizeof(uint8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(yScaleHost.data(), totalScaleElements * sizeof(uint8_t),
        yScaleDev, totalScaleElements * sizeof(uint8_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy y_scale failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(xOutHost.data(), totalElements * sizeof(uint16_t),
        xOutDev, totalElements * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy x_out failed. ERROR: %d\n", ret); return ret);

    // 8. Print results
    LOG_PRINT("\n===== Operator Execution Completed =====\n");
    LOG_PRINT("Shape: [%ld, %ld], dtype: bf16 -> fp8_e4m3fn\n\n", batch, hiddenSize);

    LOG_PRINT("--- y (fp8_e4m3fn quantized output, first 16 values) ---\n");
    for (int64_t i = 0; i < 16 && i < totalElements; i++) {
        LOG_PRINT("  y[%ld] = 0x%02x (%.4f)\n", i, yHost[i], Fp8E4m3ToFloat(yHost[i]));
    }

    LOG_PRINT("\n--- y_scale (float8_e8m0, all %ld values) ---\n", totalScaleElements);
    for (int64_t i = 0; i < totalScaleElements; i++) {
        LOG_PRINT("  y_scale[%ld] = 0x%02x\n", i, yScaleHost[i]);
    }

    LOG_PRINT("\n--- x_out (residual = x1 + x2, first 16 values as bf16->float) ---\n");
    for (int64_t i = 0; i < 16 && i < totalElements; i++) {
        LOG_PRINT("  x_out[%ld] = %.6f\n", i, Bf16ToFloat(xOutHost[i]));
    }

    // 9. Cleanup
    aclDestroyTensor(x1Tensor);
    aclDestroyTensor(x2Tensor);
    aclDestroyTensor(gammaTensor);
    aclDestroyTensor(yTensor);
    aclDestroyTensor(yScaleTensor);
    aclDestroyTensor(xOutTensor);

    aclrtFree(x1Dev);
    aclrtFree(x2Dev);
    aclrtFree(gammaDev);
    aclrtFree(yDev);
    aclrtFree(yScaleDev);
    aclrtFree(xOutDev);
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    LOG_PRINT("\n===== Test Passed =====\n");
    return 0;
}
