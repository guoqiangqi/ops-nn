/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_npu_format_cast.h"
#include "aclnnop/aclnn_quant_matmul_weight_nz.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define CHECK_FREE_RET(cond, return_expr) \
    do {                                  \
        if (!(cond)) {                    \
            Finalize(deviceId, stream);   \
            return_expr;                  \
        }                                 \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto dim : shape) {
        shapeSize *= dim;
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
    return ACL_SUCCESS;
}

template <typename T>
int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, const int64_t* storageShape,
                    int64_t storageShapeSize, void** deviceAddr, aclDataType dataType, aclTensor** tensor,
                    aclFormat format = aclFormat::ACL_FORMAT_ND)
{
    auto size = static_cast<uint64_t>(hostData.size() * sizeof(T));
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, format, storageShape,
                              storageShapeSize, *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return -1);
    return ACL_SUCCESS;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

float Bf16ToFloat(uint16_t h)
{
    uint32_t sign = (h & 0x8000U) ? 0x80000000U : 0x00000000U;
    uint32_t exponent = (h >> 7) & 0x00FFU;
    uint32_t mantissa = h & 0x007FU;
    uint32_t fBits = sign | (exponent << 23) | (mantissa << 16);
    float value = 0.0f;
    std::memcpy(&value, &fBits, sizeof(value));
    return value;
}

// Uniformly sample the 33 exactly representable values -2, -1.875, ..., 2.
void GenerateRandomFp8Data(std::vector<uint8_t>& data, std::mt19937& generator)
{
    const uint8_t positiveCodes[] = {
        0x00, 0x20, 0x28, 0x2c, 0x30, 0x32, 0x34, 0x36, 0x38,
        0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x3e, 0x3f, 0x40};
    std::uniform_int_distribution<int> distribution(-16, 16);
    for (auto& value : data) {
        const int sample = distribution(generator);
        value = positiveCodes[std::abs(sample)] | (sample < 0 ? 0x80 : 0x00);
    }
}

void GenerateRandomScaleData(std::vector<uint8_t>& data, std::mt19937& generator)
{
    // E8M0 encodes 2^(code - 127): sample 0.5, 1.0 or 2.0 per K group.
    std::uniform_int_distribution<int> distribution(126, 128);
    for (auto& value : data) {
        value = static_cast<uint8_t>(distribution(generator));
    }
}

std::vector<float> DequantizeMxFp8(const std::vector<uint8_t>& data, const std::vector<uint8_t>& scales,
                                 int64_t rows, int64_t k)
{
    std::vector<float> result(data.size());
    const int64_t scalesPerRow = ((k + 63) / 64) * 2;
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t inner = 0; inner < k; ++inner) {
            const uint8_t code = data[row * k + inner];
            const int exponent = (code >> 3) & 0x0f;
            const int mantissa = code & 0x07;
            float value = exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -9)
                                        : std::ldexp(1.0f + mantissa / 8.0f, exponent - 7);
            if (code & 0x80) {
                value = -value;
            }
            const int scaleExponent = static_cast<int>(scales[row * scalesPerRow + inner / 32]) - 127;
            result[row * k + inner] = std::ldexp(value, scaleExponent);
        }
    }
    return result;
}

// Declare this guard after the captured tensors and workspace so the model is destroyed first.
struct CapturedModel {
    aclmdlRI handle = nullptr;
    ~CapturedModel()
    {
        if (handle != nullptr) {
            const auto ret = aclmdlRIDestroy(handle);
            if (ret != ACL_SUCCESS) {
                LOG_PRINT("aclmdlRIDestroy failed. ERROR: %d\n", ret);
            }
        }
    }
};

int AclGraphQuantMatmulWeightNzMxFp8Test(int32_t deviceId, aclrtStream& stream)
{
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // MXFP8 full quantization: [4096, 128] @ [4096, 128]^T, x2 uses NZ format.
    const int64_t m = 4096;
    const int64_t n = 4096;
    const int64_t k = 128;
    const bool transposeX1 = false;
    const bool transposeX2 = true;
    const int64_t groupSize = 32LL | (1LL << 16) | (1LL << 32);

    std::vector<int64_t> x1Shape = {m, k};
    std::vector<int64_t> x2Shape = {n, k};
    std::vector<int64_t> x1ScaleShape = {m, (k + 63) / 64, 2};
    std::vector<int64_t> x2ScaleShape = {n, (k + 63) / 64, 2};
    std::vector<int64_t> outShape = {m, n};

    void* x1DeviceAddr = nullptr;
    void* x2DeviceAddr = nullptr;
    void* x2NzDeviceAddr = nullptr;
    void* x1ScaleDeviceAddr = nullptr;
    void* x2ScaleDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;

    aclTensor* x1 = nullptr;
    aclTensor* x2 = nullptr;
    aclTensor* x2Nz = nullptr;
    aclTensor* x1Scale = nullptr;
    aclTensor* x2Scale = nullptr;
    aclTensor* out = nullptr;

    // Fixed seed makes runs reproducible within the same standard-library implementation.
    const uint32_t seed = 20260914;
    std::mt19937 generator(seed);
    std::vector<uint8_t> x1HostData(GetShapeSize(x1Shape));
    std::vector<uint8_t> x2HostData(GetShapeSize(x2Shape));
    std::vector<uint8_t> x1ScaleHostData(GetShapeSize(x1ScaleShape));
    std::vector<uint8_t> x2ScaleHostData(GetShapeSize(x2ScaleShape));
    GenerateRandomFp8Data(x1HostData, generator);
    GenerateRandomFp8Data(x2HostData, generator);
    GenerateRandomScaleData(x1ScaleHostData, generator);
    GenerateRandomScaleData(x2ScaleHostData, generator);
    LOG_PRINT("MXFP8 seed=%u, inputs in [-2, 2] (step 0.125), scales in {0.5, 1, 2}.\n", seed);
    std::vector<uint16_t> outHostData(GetShapeSize(outShape), 0);

    int64_t* x2NzStorageShape = nullptr;
    uint64_t x2NzStorageShapeSize = 0;
    int actualFormat = 0;

    ret = CreateAclTensor(x1HostData, x1Shape, x1Shape.data(), x1Shape.size(), &x1DeviceAddr,
                          aclDataType::ACL_FLOAT8_E4M3FN, &x1);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x1TensorPtr(x1, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> x1DeviceAddrPtr(x1DeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(x2HostData, x2Shape, x2Shape.data(), x2Shape.size(), &x2DeviceAddr,
                          aclDataType::ACL_FLOAT8_E4M3FN, &x2);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x2TensorPtr(x2, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> x2DeviceAddrPtr(x2DeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(x1ScaleHostData, x1ScaleShape, x1ScaleShape.data(), x1ScaleShape.size(), &x1ScaleDeviceAddr,
                          aclDataType::ACL_FLOAT8_E8M0, &x1Scale);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x1ScaleTensorPtr(x1Scale, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> x1ScaleDeviceAddrPtr(x1ScaleDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(x2ScaleHostData, x2ScaleShape, x2ScaleShape.data(), x2ScaleShape.size(), &x2ScaleDeviceAddr,
                          aclDataType::ACL_FLOAT8_E8M0, &x2Scale);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x2ScaleTensorPtr(x2Scale, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> x2ScaleDeviceAddrPtr(x2ScaleDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(outHostData, outShape, outShape.data(), outShape.size(), &outDeviceAddr,
                          aclDataType::ACL_BF16, &out);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> outTensorPtr(out, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> outDeviceAddrPtr(outDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    ret = aclnnNpuFormatCastCalculateSizeAndFormat(x2, static_cast<int>(aclFormat::ACL_FORMAT_FRACTAL_NZ),
                                                   aclDataType::ACL_FLOAT8_E4M3FN, &x2NzStorageShape, &x2NzStorageShapeSize,
                                                   &actualFormat);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnNpuFormatCastCalculateSizeAndFormat failed. ERROR: %d\n", ret);
              return ret);

    CHECK_RET(x2NzStorageShape != nullptr && x2NzStorageShapeSize > 0,
              LOG_PRINT("Invalid NZ storage shape.\n"); return -1);

    // Allocate from the returned physical storage shape, including NZ padding.
    std::vector<int64_t> nzStorageShape(x2NzStorageShape, x2NzStorageShape + x2NzStorageShapeSize);
    std::vector<uint8_t> x2NzHostData(GetShapeSize(nzStorageShape), 0);
    ret = CreateAclTensor(x2NzHostData, x2Shape, x2NzStorageShape, static_cast<int64_t>(x2NzStorageShapeSize),
                          &x2NzDeviceAddr, aclDataType::ACL_FLOAT8_E4M3FN, &x2Nz, static_cast<aclFormat>(actualFormat));
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x2NzTensorPtr(x2Nz, aclDestroyTensor);
    std::unique_ptr<void, aclError (*)(void*)> x2NzDeviceAddrPtr(x2NzDeviceAddr, aclrtFree);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Create x2Nz tensor failed. ERROR: %d\n", ret); return ret);

    ret = aclnnNpuFormatCastGetWorkspaceSize(x2, x2Nz, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnNpuFormatCastGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
    void* workspaceNzAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceNzAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceNzAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate NZ workspace failed. ERROR: %d\n", ret); return ret);
        workspaceNzAddrPtr.reset(workspaceNzAddr);
    }

    ret = aclnnNpuFormatCast(workspaceNzAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnNpuFormatCast failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream after NpuFormatCast failed. ERROR: %d\n", ret);
              return ret);

    workspaceSize = 0;
    executor = nullptr;
    ret = aclnnQuantMatmulWeightNzGetWorkspaceSize(x1, x2Nz, x1Scale, x2Scale, nullptr, nullptr, nullptr, nullptr,
                                                   nullptr, transposeX1, transposeX2, groupSize, out, &workspaceSize,
                                                   &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMatmulWeightNzGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate matmul workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }

    // ND -> NZ conversion, tensor copies, workspace query and allocation are outside capture.
    // Capture the compute once; keep its tensors and workspace alive for every replay.
    CapturedModel model;
    ret = aclmdlRICaptureBegin(stream, ACL_MODEL_RI_CAPTURE_MODE_GLOBAL);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclmdlRICaptureBegin failed. ERROR: %d\n", ret); return ret);

    const auto launchRet = aclnnQuantMatmulWeightNz(workspaceAddr, workspaceSize, executor, stream);
    // Always end a successful capture, even when the captured operator reports an error.
    const auto captureRet = aclmdlRICaptureEnd(stream, &model.handle);
    CHECK_RET(launchRet == ACL_SUCCESS,
              LOG_PRINT("aclnnQuantMatmulWeightNz during capture failed. ERROR: %d\n", launchRet); return launchRet);
    CHECK_RET(captureRet == ACL_SUCCESS,
              LOG_PRINT("aclmdlRICaptureEnd failed. ERROR: %d\n", captureRet); return captureRet);
    CHECK_RET(model.handle != nullptr, LOG_PRINT("Capture returned a null model.\n"); return -1);

    const int replayCount = 3;
    const size_t outputBytes = outHostData.size() * sizeof(outHostData[0]);
    for (int replay = 0; replay < replayCount; ++replay) {
        // Clear the previous output so the final check cannot pass using an earlier replay's result.
        ret = aclrtMemset(outDeviceAddr, outputBytes, 0, outputBytes);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("clear output failed. ERROR: %d\n", ret); return ret);
        const auto executeRet = aclmdlRIExecuteAsync(model.handle, stream);
        // Synchronize before releasing any captured resources, including on an execution error.
        const auto syncRet = aclrtSynchronizeStream(stream);
        CHECK_RET(executeRet == ACL_SUCCESS,
                  LOG_PRINT("aclmdlRIExecuteAsync failed. ERROR: %d\n", executeRet); return executeRet);
        CHECK_RET(syncRet == ACL_SUCCESS,
                  LOG_PRINT("aclrtSynchronizeStream after replay failed. ERROR: %d\n", syncRet); return syncRet);
    }
    LOG_PRINT("ACL Graph: captured WeightNZ once and replayed %d times.\n", replayCount);

    std::vector<uint16_t> resultData(GetShapeSize(outShape), 0);
    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                      resultData.size() * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);

    // Compute a CPU reference from the actual FP8 bytes and each 32-element K group's scale.
    // This full check costs O(M*N*K) CPU work and is not part of NPU performance measurement.
    const auto x1Reference = DequantizeMxFp8(x1HostData, x1ScaleHostData, m, k);
    const auto x2Reference = DequantizeMxFp8(x2HostData, x2ScaleHostData, n, k);
    float maxAbsError = 0.0f;
    for (int64_t row = 0; row < m; ++row) {
        for (int64_t col = 0; col < n; ++col) {
            float expected = 0.0f;
            for (int64_t inner = 0; inner < k; ++inner) {
                expected += x1Reference[row * k + inner] * x2Reference[col * k + inner];
            }
            const float actual = Bf16ToFloat(resultData[row * n + col]);
            const float error = std::fabs(actual - expected);
            // BF16 round-to-nearest has at most 1/256 relative error for normal values.
            const float tolerance = std::fabs(expected) / 256.0f + 1.0e-6f;
            CHECK_RET(std::isfinite(actual) && error <= tolerance,
                      LOG_PRINT("result[%lld, %lld] mismatch: expected %.6f, got %.6f, tolerance %.6f\n",
                                static_cast<long long>(row), static_cast<long long>(col), expected, actual, tolerance);
                      return -1);
            if (error > maxAbsError) {
                maxAbsError = error;
            }
        }
    }
    LOG_PRINT("MXFP8 M=4096 N=4096 K=128: checked %zu outputs, max absolute error %.6f. PASS\n",
              resultData.size(), maxAbsError);
    return ACL_SUCCESS;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    auto ret = AclGraphQuantMatmulWeightNzMxFp8Test(deviceId, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("AclGraphQuantMatmulWeightNzMxFp8Test failed. ERROR: %d\n", ret);
                   return ret);

    Finalize(deviceId, stream);
    return 0;
}
