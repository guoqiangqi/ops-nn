/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS PROGRAM IS DISTRIBUTED IN THE HOPE THAT IT WILL BE USEFUL, BUT WITHOUT ANY WARRANTY; WITHOUT EVEN
 * THE IMPLIED WARRANTY OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "acl/acl.h"
#include "aclnn/opdev/op_errno.h"
#include "aclnnop/aclnn_npu_format_cast.h"
#include "aclnnop/aclnn_quant_matmul_v5.h"
#include "aclnnop/aclnn_quant_matmul_weight_nz.h"
#include "aclnnop/aclnn_weight_quant_preprocess.h"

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

namespace {
constexpr int64_t kGroupSize = 32;
constexpr int64_t kScaleGroupSize = 64;
constexpr int64_t kNzAlign = 16;
constexpr int64_t kFp4C0 = 32;
constexpr int64_t kDualScaleCount = 2;
constexpr uint8_t kFp8E4M3One = 0x38;
constexpr uint8_t kE8M0One = 0x7F;
constexpr uint8_t kE8M0SixtyFour = 0x85;
constexpr uint8_t kPackedFp4Ones = 0x22;
constexpr int64_t kDefaultM = 5;
constexpr int64_t kDefaultN = 128;
constexpr int64_t kDefaultK = 128;

size_t GetShapeSize(const std::vector<int64_t>& shape)
{
    size_t size = 1;
    for (auto dim : shape) {
        if (dim <= 0 || static_cast<size_t>(dim) > std::numeric_limits<size_t>::max() / size) {
            return 0;
        }
        size *= static_cast<size_t>(dim);
    }
    return size;
}

size_t GetTensorBytes(const std::vector<int64_t>& storageShape, aclDataType dtype)
{
    const size_t elements = GetShapeSize(storageShape);
    if (dtype == ACL_FLOAT4_E2M1) {
        return elements / 2 + elements % 2;
    }
    if (dtype == ACL_FLOAT8_E4M3FN || dtype == ACL_FLOAT8_E8M0 || dtype == ACL_UINT8) {
        return elements;
    }
    if (dtype == ACL_BF16 || dtype == ACL_FLOAT16) {
        return elements > std::numeric_limits<size_t>::max() / 2 ? 0 : elements * 2;
    }
    return 0;
}

void FreeDevice(void* ptr)
{
    if (ptr != nullptr) {
        aclrtFree(ptr);
    }
}

class Tensor {
public:
    Tensor() = default;
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;

    Tensor(Tensor&& other) noexcept : tensor_(other.tensor_), device_(std::move(other.device_))
    {
        other.tensor_ = nullptr;
    }

    Tensor& operator=(Tensor&& other) noexcept
    {
        if (this != &other) {
            Destroy();
            tensor_ = other.tensor_;
            device_ = std::move(other.device_);
            other.tensor_ = nullptr;
        }
        return *this;
    }

    ~Tensor()
    {
        Destroy();
    }

    aclTensor* Get() const
    {
        return tensor_;
    }

    void* DevicePtr() const
    {
        return device_.get();
    }

    static Tensor FromHost(const std::vector<uint8_t>& data, const std::vector<int64_t>& viewShape,
                           const std::vector<int64_t>& viewStrides, const std::vector<int64_t>& storageShape,
                           aclDataType dtype, aclFormat format)
    {
        const auto requiredBytes = GetTensorBytes(storageShape, dtype);
        CHECK_RET(requiredBytes > 0 && data.size() >= requiredBytes,
                  LOG_PRINT("host data size is smaller than tensor storage. required: %llu, actual: %zu\n",
                            static_cast<unsigned long long>(requiredBytes), data.size());
                  return Tensor());
        Tensor result;
        void* device = nullptr;
        auto ret = aclrtMalloc(&device, requiredBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return Tensor());
        result.device_ = std::shared_ptr<void>(device, FreeDevice);
        ret = aclrtMemcpy(device, requiredBytes, data.data(), requiredBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return Tensor());
        result.tensor_ = aclCreateTensor(viewShape.data(), viewShape.size(), dtype, viewStrides.data(), 0, format,
                                         storageShape.data(), storageShape.size(), device);
        CHECK_RET(result.tensor_ != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return Tensor());
        return result;
    }

    static Tensor MakeView(void* device, const std::vector<int64_t>& viewShape,
                           const std::vector<int64_t>& viewStrides, const std::vector<int64_t>& storageShape,
                           aclDataType dtype, aclFormat format)
    {
        Tensor result;
        result.device_ = std::shared_ptr<void>(device, [](void*) {});
        result.tensor_ = aclCreateTensor(viewShape.data(), viewShape.size(), dtype, viewStrides.data(), 0, format,
                                         storageShape.data(), storageShape.size(), device);
        CHECK_RET(result.tensor_ != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return Tensor());
        return result;
    }

private:
    void Destroy()
    {
        if (tensor_ != nullptr) {
            aclDestroyTensor(tensor_);
            tensor_ = nullptr;
        }
        device_.reset();
    }

    aclTensor* tensor_ = nullptr;
    std::shared_ptr<void> device_;
};

class AclRuntime {
public:
    ~AclRuntime()
    {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
        }
        if (deviceSet_) {
            aclrtResetDevice(deviceId_);
        }
        if (inited_) {
            aclFinalize();
        }
    }

    int Init(int32_t deviceId)
    {
        deviceId_ = deviceId;
        auto ret = aclInit(nullptr);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        inited_ = true;
        ret = aclrtSetDevice(deviceId);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        deviceSet_ = true;
        ret = aclrtCreateStream(&stream_);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        return ACL_SUCCESS;
    }

    aclrtStream Stream() const
    {
        return stream_;
    }

private:
    int32_t deviceId_ = 0;
    aclrtStream stream_ = nullptr;
    bool inited_ = false;
    bool deviceSet_ = false;
};

bool ParseEnvFlag(const char* name, bool defaultValue, bool& value)
{
    const char* env = std::getenv(name);
    if (env == nullptr) {
        value = defaultValue;
        return true;
    }
    const std::string text(env);
    if (text == "1" || text == "true" || text == "TRUE" || text == "on" || text == "ON") {
        value = true;
        return true;
    }
    if (text == "0" || text == "false" || text == "FALSE" || text == "off" || text == "OFF") {
        value = false;
        return true;
    }
    LOG_PRINT("%s must be one of 0/1, true/false or on/off.\n", name);
    return false;
}

std::string EnvString(const char* name, const char* defaultValue)
{
    const char* value = std::getenv(name);
    return value == nullptr ? std::string(defaultValue) : std::string(value);
}

std::vector<uint8_t> PackFp4Ones(size_t elements)
{
    return std::vector<uint8_t>(elements / 2 + elements % 2, kPackedFp4Ones);
}

int ExecuteWqp(const Tensor& weight, const Tensor& weightScale, Tensor& outWeight, Tensor& outWeightScale,
               aclrtStream stream)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnWeightQuantPreprocessGetWorkspaceSize(
        weight.Get(), weightScale.Get(), nullptr, nullptr, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0, kGroupSize,
        outWeight.Get(), outWeightScale.Get(), nullptr, nullptr, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnWeightQuantPreprocessGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);

    void* workspace = nullptr;
    std::shared_ptr<void> workspaceOwner(nullptr, FreeDevice);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate WQP workspace failed. ERROR: %d\n", ret); return ret);
        workspaceOwner.reset(workspace, FreeDevice);
    }
    ret = aclnnWeightQuantPreprocess(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return aclrtSynchronizeStream(stream);
}

int ExecuteQmm(const Tensor& x1, const Tensor& x2, const Tensor& x1Scale, const Tensor& x2Scale, Tensor& out,
               bool weightNz, bool transposeX2, aclrtStream stream)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus ret;
    if (weightNz) {
        ret = aclnnQuantMatmulWeightNzGetWorkspaceSize(x1.Get(), x2.Get(), x1Scale.Get(), x2Scale.Get(), nullptr,
                                                       nullptr, nullptr, nullptr, nullptr, false, transposeX2,
                                                       kGroupSize, out.Get(), &workspaceSize, &executor);
    } else {
        ret = aclnnQuantMatmulV5GetWorkspaceSize(x1.Get(), x2.Get(), x1Scale.Get(), x2Scale.Get(), nullptr, nullptr,
                                                 nullptr, nullptr, nullptr, false, true, kGroupSize, out.Get(),
                                                 &workspaceSize, &executor);
    }
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    void* workspace = nullptr;
    std::shared_ptr<void> workspaceOwner(nullptr, FreeDevice);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        workspaceOwner.reset(workspace, FreeDevice);
    }
    if (weightNz) {
        ret = aclnnQuantMatmulWeightNz(workspace, workspaceSize, executor, stream);
    } else {
        ret = aclnnQuantMatmulV5(workspace, workspaceSize, executor, stream);
    }
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return aclrtSynchronizeStream(stream);
}

bool VerifyOutput(const Tensor& out, size_t elements, aclrtStream stream)
{
    auto ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("synchronize output failed. ERROR: %d\n", ret); return false);

    std::vector<uint16_t> hostData(elements, 0);
    const auto bytes = hostData.size() * sizeof(hostData[0]);
    ret = aclrtMemcpy(hostData.data(), bytes, out.DevicePtr(), bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy output to host failed. ERROR: %d\n", ret); return false);

    bool hasNonZero = false;
    for (auto value : hostData) {
        uint32_t bits = static_cast<uint32_t>(value) << 16;
        float fp32 = 0.0F;
        std::memcpy(&fp32, &bits, sizeof(fp32));
        CHECK_RET(std::isfinite(fp32), LOG_PRINT("output contains a non-finite BF16 value: 0x%04x\n", value);
                  return false);
        hasNonZero = hasNonZero || fp32 != 0.0F;
    }
    CHECK_RET(hasNonZero, LOG_PRINT("output is all zeros.\n"); return false);
    return true;
}

bool MakeWeightNz(const Tensor& weightNd, int64_t n, int64_t k, Tensor& weightNz, aclrtStream stream)
{
    int64_t* dstShape = nullptr;
    uint64_t dstShapeSize = 0;
    int actualFormat = 0;
    auto ret = aclnnNpuFormatCastCalculateSizeAndFormat(weightNd.Get(), ACL_FORMAT_FRACTAL_NZ, ACL_FLOAT8_E4M3FN,
                                                        &dstShape, &dstShapeSize, &actualFormat);
    CHECK_RET(ret == ACL_SUCCESS && dstShape != nullptr && dstShapeSize > 0, return false);
    std::vector<int64_t> storageShape(dstShape, dstShape + dstShapeSize);
    delete[] dstShape;
    const auto bytes = GetTensorBytes(storageShape, ACL_FLOAT4_E2M1);
    std::vector<uint8_t> zeroData(bytes, 0);
    weightNz = Tensor::FromHost(zeroData, {n, k}, {k, 1}, storageShape, ACL_FLOAT4_E2M1,
                                static_cast<aclFormat>(actualFormat));
    CHECK_RET(weightNz.Get() != nullptr, return false);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnNpuFormatCastGetWorkspaceSize(weightNd.Get(), weightNz.Get(), &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, return false);
    void* workspace = nullptr;
    std::shared_ptr<void> workspaceOwner(nullptr, FreeDevice);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return false);
        workspaceOwner.reset(workspace, FreeDevice);
    }
    ret = aclnnNpuFormatCast(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, return false);
    return aclrtSynchronizeStream(stream) == ACL_SUCCESS;
}

int RunOne(bool useWqp, bool weightNz, bool scaleBNz)
{
    LOG_PRINT("RUN: use_wqp=%d, weight=%s, scaleB=%s\n", static_cast<int>(useWqp), weightNz ? "NZ" : "ND",
              scaleBNz ? "NZ" : "ND");

    const int64_t m = kDefaultM;
    const int64_t n = kDefaultN;
    const int64_t k = kDefaultK;
    const int64_t scaleK = (k + kScaleGroupSize - 1) / kScaleGroupSize;
    const int64_t nBlocks = (n + kNzAlign - 1) / kNzAlign;
    const std::vector<int64_t> x1Shape{m, k};
    const std::vector<int64_t> x1Strides{k, 1};
    const std::vector<int64_t> x1ScaleShape{m, scaleK, kDualScaleCount};
    const std::vector<int64_t> x1ScaleStrides{scaleK * kDualScaleCount, kDualScaleCount, 1};
    const std::vector<int64_t> outShape{m, n};
    const std::vector<int64_t> outStrides{n, 1};
    const std::vector<int64_t> rawWeightStorage{n, k};
    const std::vector<int64_t> rawWeightQmmShape{n, k};
    const std::vector<int64_t> rawWeightQmmStrides{k, 1};
    const std::vector<int64_t> wqpWeightShape{k, n};
    const std::vector<int64_t> wqpWeightStrides{1, k};
    const std::vector<int64_t> scaleNdStorage{n, scaleK, kDualScaleCount};
    const std::vector<int64_t> scaleNzStorage{nBlocks, scaleK, kNzAlign, kDualScaleCount};
    const std::vector<int64_t> scaleWqpShape{scaleK, n, kDualScaleCount};
    const std::vector<int64_t> scaleWqpStrides{kDualScaleCount, scaleK * kDualScaleCount, 1};
    const std::vector<int64_t> scaleQmmShape{n, scaleK, kDualScaleCount};
    const std::vector<int64_t> scaleQmmStrides{scaleK * kDualScaleCount, kDualScaleCount, 1};
    const std::vector<int64_t> wqpOutWeightStorage{(k + kFp4C0 - 1) / kFp4C0, (n + kNzAlign - 1) / kNzAlign,
                                                  kNzAlign, kFp4C0};

    AclRuntime runtime;
    auto ret = runtime.Init(0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    auto stream = runtime.Stream();

    std::vector<uint8_t> x1Data(GetShapeSize(x1Shape), kFp8E4M3One);
    std::vector<uint8_t> x1ScaleData(GetShapeSize(x1ScaleShape), kE8M0One);
    std::vector<uint8_t> weightData = PackFp4Ones(GetShapeSize(rawWeightStorage));
    std::vector<uint8_t> scaleData(GetShapeSize(scaleNdStorage), kE8M0SixtyFour);
    std::vector<uint8_t> outData(GetTensorBytes(outShape, ACL_BF16), 0);

    auto x1 = Tensor::FromHost(x1Data, x1Shape, x1Strides, x1Shape, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto x1Scale = Tensor::FromHost(x1ScaleData, x1ScaleShape, x1ScaleStrides, x1ScaleShape, ACL_FLOAT8_E8M0,
                                    ACL_FORMAT_ND);
    auto rawWeight = Tensor::FromHost(weightData, rawWeightQmmShape, rawWeightQmmStrides, rawWeightStorage,
                                      ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    auto out = Tensor::FromHost(outData, outShape, outStrides, outShape, ACL_BF16, ACL_FORMAT_ND);
    CHECK_RET(x1.Get() && x1Scale.Get() && rawWeight.Get() && out.Get(),
              LOG_PRINT("create common tensors failed.\n"); return ACL_ERROR_FAILURE);

    Tensor weightNzTensor;
    if (weightNz) {
        CHECK_RET(MakeWeightNz(rawWeight, n, k, weightNzTensor, stream),
                  LOG_PRINT("convert Weight ND to NZ failed.\n"); return ACL_ERROR_FAILURE);
    }

    Tensor scaleNdQmm;
    Tensor scaleNzQmm;
    if (scaleBNz) {
        std::vector<uint8_t> nzScaleData(GetShapeSize(scaleNzStorage), kE8M0SixtyFour);
        scaleNzQmm = Tensor::FromHost(nzScaleData, scaleQmmShape, scaleQmmStrides, scaleNzStorage,
                                      ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ_C0_2);
    } else {
        scaleNdQmm = Tensor::FromHost(scaleData, scaleQmmShape, scaleQmmStrides, scaleNdStorage,
                                      ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    }

    if (!weightNz && scaleBNz) {
        CHECK_RET(scaleNzQmm.Get() != nullptr, return ACL_ERROR_FAILURE);
    }

    const bool expectReject = !weightNz && scaleBNz;
    if (!useWqp) {
        const Tensor& qmmWeight = weightNz ? weightNzTensor : rawWeight;
        const Tensor& qmmScale = scaleBNz ? scaleNzQmm : scaleNdQmm;
        ret = ExecuteQmm(x1, qmmWeight, x1Scale, qmmScale, out, weightNz, true, stream);
    } else {
        Tensor wqpWeightScale;
        if (scaleBNz) {
            std::vector<uint8_t> nzScaleData(GetShapeSize(scaleNzStorage), kE8M0SixtyFour);
            wqpWeightScale = Tensor::FromHost(nzScaleData, scaleWqpShape, scaleWqpStrides, scaleNzStorage,
                                              ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ_C0_2);
        } else {
            wqpWeightScale = Tensor::FromHost(scaleData, scaleWqpShape, scaleWqpStrides, scaleNdStorage,
                                              ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
        }
        Tensor wqpWeight = Tensor::MakeView(rawWeight.DevicePtr(), wqpWeightShape, wqpWeightStrides,
                                            rawWeightStorage, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
        std::vector<uint8_t> outWeightData(GetTensorBytes(wqpOutWeightStorage, ACL_FLOAT4_E2M1), 0);
        std::vector<uint8_t> outScaleData(GetTensorBytes(scaleNzStorage, ACL_FLOAT8_E8M0), 0);
        auto wqpOutWeight = Tensor::FromHost(outWeightData, wqpWeightShape, wqpWeightStrides, wqpOutWeightStorage,
                                             ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_32);
        auto wqpOutScale = Tensor::FromHost(outScaleData, scaleWqpShape, scaleWqpStrides, scaleNzStorage,
                                            ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ_C0_2);
        CHECK_RET(wqpWeight.Get() && wqpWeightScale.Get() && wqpOutWeight.Get() && wqpOutScale.Get(),
                  return ACL_ERROR_FAILURE);
        ret = ExecuteWqp(wqpWeight, wqpWeightScale, wqpOutWeight, wqpOutScale, stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("WeightQuantPreprocess failed. ERROR: %d\n", ret); return ret);

        // WQP has a single NZ weight output contract. The ND target keeps the equivalent
        // source view so that the QMM ND format path can still be exercised after WQP runs.
        const Tensor& qmmWeight = weightNz ? wqpOutWeight : rawWeight;
        const Tensor& qmmScale = scaleBNz ? wqpOutScale : scaleNdQmm;
        ret = ExecuteQmm(x1, qmmWeight, x1Scale, qmmScale, out, weightNz, !weightNz, stream);
    }

    if (expectReject) {
        if (ret != ACLNN_ERR_PARAM_INVALID) {
            LOG_PRINT("Invalid combination Weight ND + ScaleB NZ returned %d; expected %d.\n",
                      static_cast<int>(ret), ACLNN_ERR_PARAM_INVALID);
            return ACL_ERROR_FAILURE;
        }
        LOG_PRINT("EXPECTED_REJECT PASS: Weight ND + ScaleB NZ, use_wqp=%d, ret=%d\n", static_cast<int>(useWqp),
                  static_cast<int>(ret));
        return ACL_SUCCESS;
    }

    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("QuantMatmul failed. ERROR: %d\n", ret); return ret);
    CHECK_RET(VerifyOutput(out, GetShapeSize(outShape), stream), return ACL_ERROR_FAILURE);
    LOG_PRINT("PASS: use_wqp=%d, weight=%s, scaleB=%s\n", static_cast<int>(useWqp), weightNz ? "NZ" : "ND",
              scaleBNz ? "NZ" : "ND");
    return ACL_SUCCESS;
}

bool HasFormatConfigEnv()
{
    return std::getenv("QMM_USE_WQP") != nullptr || std::getenv("QMM_WEIGHT_FORMAT") != nullptr ||
           std::getenv("QMM_SCALE_B_FORMAT") != nullptr;
}

int RunAllFormatCases()
{
    const bool useWqpValues[] = {false, true};
    const bool weightNzValues[] = {false, true};
    const bool scaleBNzValues[] = {false, true};
    for (auto useWqp : useWqpValues) {
        for (auto weightNz : weightNzValues) {
            for (auto scaleBNz : scaleBNzValues) {
                auto ret = RunOne(useWqp, weightNz, scaleBNz);
                CHECK_RET(ret == ACL_SUCCESS, return ret);
            }
        }
    }
    return ACL_SUCCESS;
}

} // namespace

int main()
{
    if (!HasFormatConfigEnv()) {
        auto ret = RunAllFormatCases();
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("QBMM MX A8W4 format matrix failed. ERROR: %d\n", ret); return ret);
        return 0;
    }

    bool useWqp = true;
    CHECK_RET(ParseEnvFlag("QMM_USE_WQP", true, useWqp), return ACL_ERROR_INVALID_PARAM);
    const std::string weightFormat = EnvString("QMM_WEIGHT_FORMAT", "nd");
    const std::string scaleBFormat = EnvString("QMM_SCALE_B_FORMAT", "nd");
    CHECK_RET(weightFormat == "nd" || weightFormat == "nz",
              LOG_PRINT("QMM_WEIGHT_FORMAT must be nd or nz.\n"); return ACL_ERROR_INVALID_PARAM);
    CHECK_RET(scaleBFormat == "nd" || scaleBFormat == "nz",
              LOG_PRINT("QMM_SCALE_B_FORMAT must be nd or nz.\n"); return ACL_ERROR_INVALID_PARAM);

    auto ret = RunOne(useWqp, weightFormat == "nz", scaleBFormat == "nz");
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("QBMM MX A8W4 format case failed. ERROR: %d\n", ret); return ret);
    return 0;
}
