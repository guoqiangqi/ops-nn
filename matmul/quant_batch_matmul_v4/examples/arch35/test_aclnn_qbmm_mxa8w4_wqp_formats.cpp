/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
constexpr size_t kFp4ElementsPerByte = 2;
constexpr size_t kBytesPerBf16 = 2;
constexpr int64_t kE8M0Bias = 127;
constexpr uint8_t kE8M0BaseCode = 126;
constexpr int64_t kE8M0PatternCount = 4;
constexpr double kRelativeTolerance = 0.02;
constexpr double kAbsoluteTolerance = 1e-3;
constexpr int64_t kScaleExponentStep = 1;
constexpr size_t kFp8CodeCount = 6;
constexpr size_t kFp4CodeCount = 6;
constexpr size_t kDataPatternStride = 5;
constexpr int64_t kScaleRowDivisor = 2;
constexpr int64_t kScaleKgWeight = 2;
constexpr int64_t kX1ScaleSeed = 1;
constexpr int64_t kX2ScaleSeed = 3;
constexpr uint8_t kNibbleMask = 0x0FU;
constexpr uint32_t kNibbleShift = 4U;
constexpr uint32_t kFp8SignShift = 7U;
constexpr uint32_t kFp8ExponentShift = 3U;
constexpr uint32_t kFp8ExponentMask = 0x0FU;
constexpr uint32_t kFp8MantissaMask = 0x07U;
constexpr int kFp8ExponentBias = 7;
constexpr int kFp8SubnormalExponent = -6;
constexpr float kFp8MantissaScale = 8.0F;
constexpr uint32_t kFp4SignShift = 3U;
constexpr uint32_t kFp4ExponentShift = 1U;
constexpr uint32_t kFp4ExponentMask = 0x03U;
constexpr uint32_t kFp4MantissaMask = 0x01U;
constexpr int kFp4ExponentBias = 1;
constexpr float kFp4HalfMantissa = 0.5F;
constexpr uint32_t kFp32HighHalfShift = 16U;
constexpr uint32_t kBf16RoundingBias = 0x7FFFU;

constexpr uint8_t kFp8Codes[kFp8CodeCount] = {0x38, 0x30, 0x40, 0xB8, 0x3C, 0x34};
constexpr uint8_t kFp4Codes[kFp4CodeCount] = {0x2, 0x4, 0xA, 0xC, 0x3, 0xB};

struct ShapeCase {
    int64_t m;
    int64_t n;
    int64_t k;
};

constexpr ShapeCase kShapeCases[] = {
    {1, 128, 64},
    {5, 24, 128},
    {3, 40, 200},
};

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
        return elements / kFp4ElementsPerByte + elements % kFp4ElementsPerByte;
    }
    if (dtype == ACL_FLOAT8_E4M3FN || dtype == ACL_FLOAT8_E8M0 || dtype == ACL_UINT8) {
        return elements;
    }
    if (dtype == ACL_BF16 || dtype == ACL_FLOAT16) {
        return elements > std::numeric_limits<size_t>::max() / kBytesPerBf16 ? 0 : elements * kBytesPerBf16;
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

    ~Tensor() { Destroy(); }

    aclTensor* Get() const { return tensor_; }

    void* DevicePtr() const { return device_.get(); }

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

    static Tensor MakeView(void* device, const std::vector<int64_t>& viewShape, const std::vector<int64_t>& viewStrides,
                           const std::vector<int64_t>& storageShape, aclDataType dtype, aclFormat format)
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

    aclrtStream Stream() const { return stream_; }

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

struct CaseGeometry {
    ShapeCase shape{};
    int64_t scaleK = 0;
    int64_t nBlocks = 0;
    std::vector<int64_t> x1Shape;
    std::vector<int64_t> x1Strides;
    std::vector<int64_t> x1ScaleShape;
    std::vector<int64_t> x1ScaleStrides;
    std::vector<int64_t> outShape;
    std::vector<int64_t> outStrides;
    std::vector<int64_t> rawWeightStorage;
    std::vector<int64_t> rawWeightQmmShape;
    std::vector<int64_t> rawWeightQmmStrides;
    std::vector<int64_t> wqpWeightShape;
    std::vector<int64_t> wqpWeightStrides;
    std::vector<int64_t> scaleNdStorage;
    std::vector<int64_t> scaleNzStorage;
    std::vector<int64_t> scaleWqpShape;
    std::vector<int64_t> scaleWqpNdStrides;
    std::vector<int64_t> scaleNzStrides;
    std::vector<int64_t> scaleQmmShape;
    std::vector<int64_t> scaleQmmStrides;
    std::vector<int64_t> wqpOutWeightStorage;
};

struct HostInputs {
    std::vector<uint8_t> x1;
    std::vector<uint8_t> weightPacked;
    std::vector<uint8_t> x1Scale;
    std::vector<uint8_t> x2ScaleLogical;
    std::vector<uint8_t> x2ScaleNd;
    std::vector<uint8_t> x2ScaleNz;
};

int64_t CeilDiv(int64_t value, int64_t divisor) { return (value + divisor - 1) / divisor; }

CaseGeometry MakeGeometry(const ShapeCase& shape)
{
    CaseGeometry geometry;
    const int64_t m = shape.m;
    const int64_t n = shape.n;
    const int64_t k = shape.k;
    geometry.shape = shape;
    geometry.scaleK = CeilDiv(k, kScaleGroupSize);
    geometry.nBlocks = CeilDiv(n, kNzAlign);
    geometry.x1Shape = {m, k};
    geometry.x1Strides = {k, 1};
    geometry.x1ScaleShape = {m, geometry.scaleK, kDualScaleCount};
    geometry.x1ScaleStrides = {geometry.scaleK * kDualScaleCount, kDualScaleCount, 1};
    geometry.outShape = {m, n};
    geometry.outStrides = {n, 1};
    geometry.rawWeightStorage = {n, k};
    geometry.rawWeightQmmShape = {n, k};
    geometry.rawWeightQmmStrides = {k, 1};
    geometry.wqpWeightShape = {k, n};
    geometry.wqpWeightStrides = {1, k};
    geometry.scaleNdStorage = {n, geometry.scaleK, kDualScaleCount};
    geometry.scaleNzStorage = {geometry.nBlocks, geometry.scaleK, kNzAlign, kDualScaleCount};
    geometry.scaleWqpShape = {geometry.scaleK, n, kDualScaleCount};
    geometry.scaleWqpNdStrides = {kDualScaleCount, geometry.scaleK * kDualScaleCount, 1};
    geometry.scaleNzStrides = {n * kDualScaleCount, kDualScaleCount, 1};
    geometry.scaleQmmShape = {n, geometry.scaleK, kDualScaleCount};
    geometry.scaleQmmStrides = {geometry.scaleK * kDualScaleCount, kDualScaleCount, 1};
    geometry.wqpOutWeightStorage = {CeilDiv(k, kFp4C0), geometry.nBlocks, kNzAlign, kFp4C0};
    return geometry;
}

uint8_t EncodeScale(int64_t row, int64_t group, int64_t lane, int64_t seed)
{
    const int64_t pattern = row / kScaleRowDivisor + group * kScaleKgWeight + lane + seed;
    return static_cast<uint8_t>(kE8M0BaseCode + pattern % kE8M0PatternCount);
}

void BuildX1Inputs(const CaseGeometry& geometry, HostInputs& inputs)
{
    const auto& shape = geometry.shape;
    for (size_t idx = 0; idx < inputs.x1.size(); ++idx) {
        inputs.x1[idx] = kFp8Codes[(idx * kDataPatternStride + kX1ScaleSeed) % kFp8CodeCount];
    }
    for (int64_t row = 0; row < shape.m; ++row) {
        for (int64_t group = 0; group < geometry.scaleK; ++group) {
            for (int64_t lane = 0; lane < kDualScaleCount; ++lane) {
                const size_t idx = static_cast<size_t>((row * geometry.scaleK + group) * kDualScaleCount + lane);
                inputs.x1Scale[idx] = EncodeScale(row, group, lane, kX1ScaleSeed);
            }
        }
    }
}

void BuildScaleInputs(const CaseGeometry& geometry, HostInputs& inputs)
{
    const auto& shape = geometry.shape;
    for (int64_t column = 0; column < shape.n; ++column) {
        for (int64_t group = 0; group < geometry.scaleK; ++group) {
            for (int64_t lane = 0; lane < kDualScaleCount; ++lane) {
                const auto code = EncodeScale(column, group, lane, kX2ScaleSeed);
                const size_t logicalIdx = static_cast<size_t>((group * shape.n + column) * kDualScaleCount + lane);
                const size_t ndIdx = static_cast<size_t>((column * geometry.scaleK + group) * kDualScaleCount + lane);
                const size_t nzIdx = static_cast<size_t>(
                    (((column / kNzAlign) * geometry.scaleK + group) * kNzAlign + column % kNzAlign) * kDualScaleCount +
                    lane);
                inputs.x2ScaleLogical[logicalIdx] = code;
                inputs.x2ScaleNd[ndIdx] = code;
                inputs.x2ScaleNz[nzIdx] = code;
            }
        }
    }
}

void BuildWeightInput(const CaseGeometry& geometry, HostInputs& inputs)
{
    for (size_t idx = 0; idx < GetShapeSize(geometry.rawWeightStorage); ++idx) {
        const auto code = kFp4Codes[(idx * kDataPatternStride + kX2ScaleSeed) % kFp4CodeCount];
        if (idx % kFp4ElementsPerByte == 0) {
            inputs.weightPacked[idx / kFp4ElementsPerByte] |= code;
        } else {
            inputs.weightPacked[idx / kFp4ElementsPerByte] |= static_cast<uint8_t>(code << kNibbleShift);
        }
    }
}

HostInputs BuildHostInputs(const CaseGeometry& geometry)
{
    const auto& shape = geometry.shape;
    HostInputs inputs;
    inputs.x1.resize(GetShapeSize(geometry.x1Shape));
    inputs.x1Scale.resize(GetShapeSize(geometry.x1ScaleShape));
    inputs.x2ScaleLogical.resize(GetShapeSize({geometry.scaleK, shape.n, kDualScaleCount}));
    inputs.x2ScaleNd.resize(GetShapeSize(geometry.scaleNdStorage));
    inputs.x2ScaleNz.resize(GetShapeSize(geometry.scaleNzStorage));
    inputs.weightPacked.resize(GetTensorBytes(geometry.rawWeightStorage, ACL_FLOAT4_E2M1), 0);
    BuildX1Inputs(geometry, inputs);
    BuildScaleInputs(geometry, inputs);
    BuildWeightInput(geometry, inputs);
    return inputs;
}

float Fp8E4m3ToFloat(uint8_t bits)
{
    const int sign = (bits >> kFp8SignShift) & 1U;
    const int exponent = (bits >> kFp8ExponentShift) & kFp8ExponentMask;
    const int mantissa = bits & kFp8MantissaMask;
    const float magnitude = exponent == 0 ?
                                std::ldexp(static_cast<float>(mantissa) / kFp8MantissaScale, kFp8SubnormalExponent) :
                                std::ldexp(1.0F + static_cast<float>(mantissa) / kFp8MantissaScale,
                                           exponent - kFp8ExponentBias);
    return sign == 0 ? magnitude : -magnitude;
}

float Fp4E2m1ToFloat(uint8_t bits)
{
    const int sign = (bits >> kFp4SignShift) & 1U;
    const int exponent = (bits >> kFp4ExponentShift) & kFp4ExponentMask;
    const int mantissa = bits & kFp4MantissaMask;
    const float magnitude = exponent == 0 ? kFp4HalfMantissa * static_cast<float>(mantissa) :
                                            std::ldexp(1.0F + kFp4HalfMantissa * static_cast<float>(mantissa),
                                                       exponent - kFp4ExponentBias);
    return sign == 0 ? magnitude : -magnitude;
}

float E8m0ToFloat(uint8_t bits)
{
    if (bits == std::numeric_limits<uint8_t>::max()) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return std::ldexp(1.0F, static_cast<int>(bits) - kE8M0Bias);
}

float GetFp4Element(const HostInputs& inputs, int64_t n, int64_t k, int64_t kExtent)
{
    const size_t packedIdx = static_cast<size_t>(n * (kExtent / kFp4ElementsPerByte) + k / kFp4ElementsPerByte);
    const uint8_t packed = inputs.weightPacked[packedIdx];
    const uint8_t code = k % kFp4ElementsPerByte == 0 ? packed & kNibbleMask : (packed >> kNibbleShift) & kNibbleMask;
    return Fp4E2m1ToFloat(code);
}

std::vector<float> ComputeReference(const HostInputs& inputs, const CaseGeometry& geometry,
                                    int64_t scaleExponentOffset = 0)
{
    const auto& shape = geometry.shape;
    std::vector<float> expected(static_cast<size_t>(shape.m * shape.n), 0.0F);
    for (int64_t m = 0; m < shape.m; ++m) {
        for (int64_t n = 0; n < shape.n; ++n) {
            float sum = 0.0F;
            for (int64_t k = 0; k < shape.k; ++k) {
                const int64_t logicalGroup = k / kGroupSize;
                const int64_t group = logicalGroup / kDualScaleCount;
                const int64_t lane = logicalGroup % kDualScaleCount;
                const size_t x1ScaleIdx = static_cast<size_t>((m * geometry.scaleK + group) * kDualScaleCount + lane);
                const size_t x2ScaleIdx = static_cast<size_t>((group * shape.n + n) * kDualScaleCount + lane);
                const float x1Scale = E8m0ToFloat(
                    static_cast<uint8_t>(inputs.x1Scale[x1ScaleIdx] + scaleExponentOffset));
                const float x2Scale = E8m0ToFloat(
                    static_cast<uint8_t>(inputs.x2ScaleLogical[x2ScaleIdx] + scaleExponentOffset));
                const float x1Value = Fp8E4m3ToFloat(inputs.x1[static_cast<size_t>(m * shape.k + k)]);
                const float weightValue = GetFp4Element(inputs, n, k, shape.k);
                sum += (x1Value * x1Scale) * (weightValue * x2Scale);
            }
            expected[static_cast<size_t>(m * shape.n + n)] = sum;
        }
    }
    return expected;
}

uint16_t FloatToBf16(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t roundingBias = kBf16RoundingBias + ((bits >> kFp32HighHalfShift) & 1U);
    bits += roundingBias;
    return static_cast<uint16_t>(bits >> kFp32HighHalfShift);
}

float Bf16ToFloat(uint16_t bits)
{
    const uint32_t fp32Bits = static_cast<uint32_t>(bits) << kFp32HighHalfShift;
    float value = 0.0F;
    std::memcpy(&value, &fp32Bits, sizeof(value));
    return value;
}

bool CompareVectors(const std::vector<uint16_t>& actual, const std::vector<float>& expected, bool report)
{
    if (actual.size() != expected.size()) {
        return false;
    }
    size_t mismatchCount = 0;
    double maxDiff = 0.0;
    for (size_t idx = 0; idx < actual.size(); ++idx) {
        const float actualValue = Bf16ToFloat(actual[idx]);
        const double diff = std::fabs(static_cast<double>(actualValue) - expected[idx]);
        const double tolerance = kAbsoluteTolerance +
                                 kRelativeTolerance * std::fabs(static_cast<double>(expected[idx]));
        maxDiff = std::max(maxDiff, diff);
        if (!std::isfinite(actualValue) || diff > tolerance) {
            if (report && mismatchCount == 0) {
                LOG_PRINT("first mismatch at %zu: actual=%g expected=%g tolerance=%g\n", idx,
                          static_cast<double>(actualValue), expected[idx], tolerance);
            }
            ++mismatchCount;
        }
    }
    if (report) {
        LOG_PRINT("reference compare: max_abs_diff=%g mismatches=%zu/%zu\n", maxDiff, mismatchCount, expected.size());
    }
    return mismatchCount == 0;
}

int ExecuteWqp(const Tensor& weight, const Tensor& weightScale, Tensor& outWeight, Tensor& outWeightScale,
               aclrtStream stream)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnWeightQuantPreprocessGetWorkspaceSize(
        weight.Get(), weightScale.Get(), nullptr, nullptr, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0, kGroupSize,
        outWeight.Get(), outWeightScale.Get(), nullptr, nullptr, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnWeightQuantPreprocessGetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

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

bool ReadOutput(const Tensor& out, size_t elements, aclrtStream stream, std::vector<uint16_t>& hostData)
{
    auto ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("synchronize output failed. ERROR: %d\n", ret); return false);
    hostData.assign(elements, 0);
    const auto bytes = hostData.size() * sizeof(hostData[0]);
    ret = aclrtMemcpy(hostData.data(), bytes, out.DevicePtr(), bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy output to host failed. ERROR: %d\n", ret); return false);
    return true;
}

bool VerifyOutput(const Tensor& out, const HostInputs& inputs, const CaseGeometry& geometry, aclrtStream stream)
{
    std::vector<uint16_t> hostData;
    CHECK_RET(ReadOutput(out, GetShapeSize(geometry.outShape), stream, hostData), return false);
    const auto expected = ComputeReference(inputs, geometry);
    CHECK_RET(CompareVectors(hostData, expected, true), return false);
    CHECK_RET(!expected.empty() && expected[0] != 0.0F, LOG_PRINT("reference first element is zero.\n"); return false);

    std::vector<uint16_t> firstOnly(expected.size(), 0);
    firstOnly[0] = FloatToBf16(expected[0]);
    CHECK_RET(!CompareVectors(firstOnly, expected, false),
              LOG_PRINT("comparator accepted a first-element-only output.\n");
              return false);

    const auto wrongScale = ComputeReference(inputs, geometry, kScaleExponentStep);
    CHECK_RET(!CompareVectors(hostData, wrongScale, false), LOG_PRINT("comparator accepted a wrong-scale reference.\n");
              return false);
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

struct CommonTensors {
    Tensor x1;
    Tensor x1Scale;
    Tensor rawWeight;
    Tensor out;
};

bool CreateCommonTensors(const HostInputs& inputs, const CaseGeometry& geometry, CommonTensors& tensors)
{
    std::vector<uint8_t> outData(GetTensorBytes(geometry.outShape, ACL_BF16), 0);
    tensors.x1 = Tensor::FromHost(inputs.x1, geometry.x1Shape, geometry.x1Strides, geometry.x1Shape, ACL_FLOAT8_E4M3FN,
                                  ACL_FORMAT_ND);
    tensors.x1Scale = Tensor::FromHost(inputs.x1Scale, geometry.x1ScaleShape, geometry.x1ScaleStrides,
                                       geometry.x1ScaleShape, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    tensors.rawWeight = Tensor::FromHost(inputs.weightPacked, geometry.rawWeightQmmShape, geometry.rawWeightQmmStrides,
                                         geometry.rawWeightStorage, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    tensors.out = Tensor::FromHost(outData, geometry.outShape, geometry.outStrides, geometry.outShape, ACL_BF16,
                                   ACL_FORMAT_ND);
    return tensors.x1.Get() && tensors.x1Scale.Get() && tensors.rawWeight.Get() && tensors.out.Get();
}

Tensor MakeScaleTensor(const HostInputs& inputs, const CaseGeometry& geometry, bool scaleBNz, bool wqpView)
{
    const auto& data = scaleBNz ? inputs.x2ScaleNz : inputs.x2ScaleNd;
    const bool useNzView = wqpView || scaleBNz;
    const auto& shape = useNzView ? geometry.scaleWqpShape : geometry.scaleQmmShape;
    const auto& strides = scaleBNz ? geometry.scaleNzStrides :
                                     (wqpView ? geometry.scaleWqpNdStrides : geometry.scaleQmmStrides);
    const auto& storage = scaleBNz ? geometry.scaleNzStorage : geometry.scaleNdStorage;
    const auto format = scaleBNz ? ACL_FORMAT_FRACTAL_NZ_C0_2 : ACL_FORMAT_ND;
    return Tensor::FromHost(data, shape, strides, storage, ACL_FLOAT8_E8M0, format);
}

int RunDirectQmm(CommonTensors& tensors, const HostInputs& inputs, const CaseGeometry& geometry, const Tensor& weight,
                 bool weightNz, bool scaleBNz, aclrtStream stream)
{
    auto scale = MakeScaleTensor(inputs, geometry, scaleBNz, false);
    CHECK_RET(scale.Get() != nullptr, return ACL_ERROR_FAILURE);
    return ExecuteQmm(tensors.x1, weight, tensors.x1Scale, scale, tensors.out, weightNz, true, stream);
}

int RunWqpThenQmm(CommonTensors& tensors, const HostInputs& inputs, const CaseGeometry& geometry, const Tensor& weight,
                  bool weightNz, bool scaleBNz, aclrtStream stream)
{
    auto wqpWeightScale = MakeScaleTensor(inputs, geometry, scaleBNz, true);
    auto wqpWeight = Tensor::MakeView(tensors.rawWeight.DevicePtr(), geometry.wqpWeightShape, geometry.wqpWeightStrides,
                                      geometry.rawWeightStorage, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    std::vector<uint8_t> outWeightData(GetTensorBytes(geometry.wqpOutWeightStorage, ACL_FLOAT4_E2M1), 0);
    std::vector<uint8_t> outScaleData(GetTensorBytes(geometry.scaleNzStorage, ACL_FLOAT8_E8M0), 0);
    auto wqpOutWeight = Tensor::FromHost(outWeightData, geometry.wqpWeightShape, geometry.wqpWeightStrides,
                                         geometry.wqpOutWeightStorage, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_32);
    auto wqpOutScale = Tensor::FromHost(outScaleData, geometry.scaleWqpShape, geometry.scaleNzStrides,
                                        geometry.scaleNzStorage, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ_C0_2);
    CHECK_RET(wqpWeight.Get() && wqpWeightScale.Get() && wqpOutWeight.Get() && wqpOutScale.Get(),
              return ACL_ERROR_FAILURE);
    auto ret = ExecuteWqp(wqpWeight, wqpWeightScale, wqpOutWeight, wqpOutScale, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("WeightQuantPreprocess failed. ERROR: %d\n", ret); return ret);

    auto qmmWeight = weightNz ? Tensor::MakeView(wqpOutWeight.DevicePtr(), geometry.rawWeightQmmShape,
                                                 geometry.rawWeightQmmStrides, geometry.wqpOutWeightStorage,
                                                 ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_32) :
                                Tensor();
    auto scaleNdQmm = scaleBNz ? Tensor() : MakeScaleTensor(inputs, geometry, false, false);
    const Tensor& qmmWeightRef = weightNz ? qmmWeight : weight;
    const Tensor& qmmScale = scaleBNz ? wqpOutScale : scaleNdQmm;
    return ExecuteQmm(tensors.x1, qmmWeightRef, tensors.x1Scale, qmmScale, tensors.out, weightNz, true, stream);
}

int RunOne(bool useWqp, bool weightNz, bool scaleBNz, const ShapeCase& shapeCase)
{
    const auto geometry = MakeGeometry(shapeCase);
    const auto inputs = BuildHostInputs(geometry);
    LOG_PRINT("RUN: use_wqp=%d, weight=%s, scaleB=%s, M/N/K=%ld/%ld/%ld\n", static_cast<int>(useWqp),
              weightNz ? "NZ" : "ND", scaleBNz ? "NZ" : "ND", shapeCase.m, shapeCase.n, shapeCase.k);

    AclRuntime runtime;
    auto ret = runtime.Init(0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    CommonTensors tensors;
    CHECK_RET(CreateCommonTensors(inputs, geometry, tensors), LOG_PRINT("create common tensors failed.\n");
              return ACL_ERROR_FAILURE);

    Tensor weightNzTensor;
    if (weightNz && !MakeWeightNz(tensors.rawWeight, shapeCase.n, shapeCase.k, weightNzTensor, runtime.Stream())) {
        LOG_PRINT("convert Weight ND to NZ failed.\n");
        return ACL_ERROR_FAILURE;
    }
    const Tensor& qmmWeight = weightNz ? weightNzTensor : tensors.rawWeight;
    ret = useWqp ? RunWqpThenQmm(tensors, inputs, geometry, qmmWeight, weightNz, scaleBNz, runtime.Stream()) :
                   RunDirectQmm(tensors, inputs, geometry, qmmWeight, weightNz, scaleBNz, runtime.Stream());

    const bool expectReject = !weightNz && scaleBNz;
    if (expectReject) {
        CHECK_RET(ret == ACLNN_ERR_PARAM_INVALID, LOG_PRINT("Weight ND + ScaleB NZ returned %d; expected %d.\n",
                                                            static_cast<int>(ret), ACLNN_ERR_PARAM_INVALID);
                  return ACL_ERROR_FAILURE);
        LOG_PRINT("EXPECTED_REJECT PASS: use_wqp=%d\n", static_cast<int>(useWqp));
        return ACL_SUCCESS;
    }
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("QuantMatmul failed. ERROR: %d\n", ret); return ret);
    CHECK_RET(VerifyOutput(tensors.out, inputs, geometry, runtime.Stream()), return ACL_ERROR_FAILURE);
    LOG_PRINT("PASS: use_wqp=%d, weight=%s, scaleB=%s, M/N/K=%ld/%ld/%ld\n", static_cast<int>(useWqp),
              weightNz ? "NZ" : "ND", scaleBNz ? "NZ" : "ND", shapeCase.m, shapeCase.n, shapeCase.k);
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
    for (const auto& shapeCase : kShapeCases) {
        for (auto useWqp : useWqpValues) {
            for (auto weightNz : weightNzValues) {
                for (auto scaleBNz : scaleBNzValues) {
                    auto ret = RunOne(useWqp, weightNz, scaleBNz, shapeCase);
                    CHECK_RET(ret == ACL_SUCCESS, return ret);
                }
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
    CHECK_RET(weightFormat == "nd" || weightFormat == "nz", LOG_PRINT("QMM_WEIGHT_FORMAT must be nd or nz.\n");
              return ACL_ERROR_INVALID_PARAM);
    CHECK_RET(scaleBFormat == "nd" || scaleBFormat == "nz", LOG_PRINT("QMM_SCALE_B_FORMAT must be nd or nz.\n");
              return ACL_ERROR_INVALID_PARAM);

    for (const auto& shapeCase : kShapeCases) {
        auto ret = RunOne(useWqp, weightFormat == "nz", scaleBFormat == "nz", shapeCase);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("QBMM MX A8W4 format case failed. ERROR: %d\n", ret); return ret);
    }
    return 0;
}
