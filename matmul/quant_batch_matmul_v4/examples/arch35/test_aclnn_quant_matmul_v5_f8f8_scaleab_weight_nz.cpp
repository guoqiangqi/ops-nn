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
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn/opdev/float8_e4m3fn.h"
#include "aclnn/opdev/op_errno.h"
#include "aclnnop/aclnn_quant_matmul_v5.h"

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

#define CEIL_DIV(x, y) (((x) + (y) - 1) / (y))

// MX quantization: pass the plain K group size 32 (same as the other MX examples and the TTK
// cases). The op receives this raw value and the host tiling requires it to be 32; the checker
// infers the [gsM, gsN, gsK] = [1, 1, 32] encoding internally.
constexpr int64_t kGroupSize = 32;

// E8M0: 1 sign bit + 7 exponent bits, bias 127.
constexpr uint8_t kScaleOne = 0b01111111; // 2^0
constexpr uint8_t kScaleTwo = 0b10000000; // 2^1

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
    // 固定写法，资源初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

void Finalize(int32_t deviceId, aclrtStream stream)
{
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
}

float Bf16ToFloat(uint16_t value)
{
    uint32_t bits = static_cast<uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

// Quantize a host float to FLOAT8_E4M3FN (round-to-nearest via the CANN host struct).
uint8_t FloatToE4M3(float value)
{
    return op::Float8E4M3FN(value).value;
}

// Deterministic e4m3-exact pattern: multiples of 0.125 within [-1, 1].
float PatternValue(int64_t i, int64_t j, int64_t seed)
{
    return static_cast<float>(static_cast<int64_t>(i * 3 + j * 5 + seed * 7) % 16 - 8) / 8.0f;
}

int CreateAclTensor(const void* hostData, size_t dataSize, const std::vector<int64_t>& viewShape,
                    const std::vector<int64_t>& viewStrides, const std::vector<int64_t>& storageShape,
                    aclDataType dataType, aclFormat format, void** deviceAddr, aclTensor** tensor)
{
    auto ret = aclrtMalloc(deviceAddr, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, dataSize, hostData, dataSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    const int64_t* strides = viewStrides.empty() ? nullptr : viewStrides.data();
    *tensor = aclCreateTensor(viewShape.data(), viewShape.size(), dataType, strides, 0, format, storageShape.data(),
                              storageShape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, LOG_PRINT("aclCreateTensor failed.\n"); return ACL_ERROR_INVALID_PARAM);
    return ACL_SUCCESS;
}

// Build the 8-bit weight NZ staging: storage (k1, n1, 16, 32), k1 = ceil(k/32), n1 = ceil(n/16).
// element [k1][n1][n0][k0] = weight[k1 * 32 + k0][n1 * 16 + n0].
std::vector<uint8_t> BuildWeightZn(const std::vector<uint8_t>& weight, const std::vector<int64_t>& weightShape,
                                   const std::vector<int64_t>& znShape)
{
    int64_t k = weightShape[0];
    int64_t n = weightShape[1];
    int64_t k1 = znShape[0];
    int64_t n1 = znShape[1];
    std::vector<uint8_t> zn(GetShapeSize(znShape), 0);
    for (int64_t i = 0; i < k; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            int64_t k1Idx = i / 32;
            int64_t k0Idx = i % 32;
            int64_t n1Idx = j / 16;
            int64_t n0Idx = j % 16;
            zn[(((k1Idx * n1 + n1Idx) * 16) + n0Idx) * 32 + k0Idx] = weight[i * n + j];
        }
    }
    return zn;
}

// ---------------------------------------------------------------------------
// scaleB (x2Scale) format helpers for the ND/NZ format-distinction matrix.
// Scale ND  : logical [X, Kg, 2], element (x, g, t) at (x*Kg + g)*2 + t.
// Scale NZ  : origin/view [Kg, X, 2], storage (ceil(X/16), Kg, 16, 2),
//             element (x, g, t) at ((x/16)*Kg + g)*16*2 + (x%16)*2 + t.
// ---------------------------------------------------------------------------

// Non-uniform scaleB exponent, deliberately NON-affine in (n, g, t): an affine pattern
// (e.g. (n + 2*g + t) % 4) is multiset-invariant under the NZ<->ND index permutation and
// would make a format mis-declaration invisible for these shapes. This pattern changes the
// per-column exponent multiset under both misread directions, so the mismatch cases (c1/c2)
// are detectable.
uint8_t ScaleBExp(int64_t n, int64_t g, int64_t t)
{
    return static_cast<uint8_t>((((n % 2) * 2) + (g % 2) + t) % 4);
}

// Build canonical ND scale bytes [X, Kg, 2] with exponents from expFn.
std::vector<uint8_t> BuildScaleNdBytes(int64_t xDim, int64_t kg, uint8_t (*expFn)(int64_t, int64_t, int64_t))
{
    std::vector<uint8_t> nd(xDim * kg * 2, 0);
    for (int64_t x = 0; x < xDim; ++x) {
        for (int64_t g = 0; g < kg; ++g) {
            for (int64_t t = 0; t < 2; ++t) {
                nd[(x * kg + g) * 2 + t] = static_cast<uint8_t>(127 + expFn(x, g, t));
            }
        }
    }
    return nd;
}

// Pack canonical ND scale [X, Kg, 2] into the scale NZ storage (ceil(X/16), Kg, 16, 2).
std::vector<uint8_t> BuildScaleNz(const std::vector<uint8_t>& scaleNd, int64_t xDim, int64_t kg)
{
    std::vector<uint8_t> nz(CEIL_DIV(xDim, 16) * kg * 16 * 2, 0);
    for (int64_t x = 0; x < xDim; ++x) {
        for (int64_t g = 0; g < kg; ++g) {
            for (int64_t t = 0; t < 2; ++t) {
                nz[(((x / 16) * kg + g) * 16 + (x % 16)) * 2 + t] = scaleNd[(x * kg + g) * 2 + t];
            }
        }
    }
    return nz;
}


// run one case with optional negative overrides; expectFailure > 0 means only the first GetWorkspaceSize
// stage is executed and the return code must be ACLNN_ERR_PARAM_INVALID.
// scaleBFormatNz   : declare x2Scale as pre-staged FRACTAL_NZ (origin [Kg, N, 2], storage (ceil(N/16), Kg, 16, 2));
// scaleBViewXFirst : with scaleBFormatNz, use the X-first view [N, Kg, 2] instead of the canonical [Kg, N, 2];
// scaleAFormatNz   : declare x1Scale as FRACTAL_NZ (unsupported, must be rejected).
int RunCase(aclrtStream stream, int64_t m, int64_t k, int64_t n, bool weightNz, bool transposeX2,
            const std::vector<uint8_t>& x1Data, const std::vector<uint8_t>& weightData,
            const std::vector<uint8_t>& x1ScaleData, const std::vector<uint8_t>& x2ScaleData,
            const std::vector<int64_t>& x2StorageShapeOverride, std::vector<uint16_t>& resultData,
            bool expectFailure = false, bool scaleBFormatNz = false, bool scaleAFormatNz = false,
            bool scaleBViewXFirst = false)
{
    const bool transposeX1 = false;
    int64_t scaleK = CEIL_DIV(k, 64); // aclnn MX scale K dimension

    std::vector<int64_t> x1Shape = {m, k};
    std::vector<int64_t> x1Strides = {k, 1};
    std::vector<int64_t> x1ScaleShape = {m, scaleK, 2};
    std::vector<int64_t> x1ScaleStrides = {scaleK * 2, 2, 1};
    std::vector<int64_t> x2ScaleShape = {n, scaleK, 2};
    std::vector<int64_t> x2ScaleStrides = {scaleK * 2, 2, 1};
    std::vector<int64_t> outShape = {m, n};
    std::vector<int64_t> outStrides = {n, 1};

    // x2: view is (N, K) when transposeX2 is true; the ND storage is the N-major (N, K) matrix,
    // the FRACTAL_NZ storage is the canonical 8-bit weight NZ layout (k1, n1, 16, 32).
    std::vector<int64_t> x2ViewShape = {n, k};
    std::vector<int64_t> x2StorageShape = weightNz ? std::vector<int64_t>{CEIL_DIV(k, 32), CEIL_DIV(n, 16), 16, 32} :
                                                     std::vector<int64_t>{n, k};
    if (!x2StorageShapeOverride.empty()) {
        x2StorageShape = x2StorageShapeOverride;
    }
    std::vector<int64_t> x2Strides = weightNz ? std::vector<int64_t>{} : std::vector<int64_t>{k, 1};
    aclFormat x2Format = weightNz ? ACL_FORMAT_FRACTAL_NZ : ACL_FORMAT_ND;

    std::vector<uint8_t> weightZn = weightData;
    if (weightNz) {
        weightZn = BuildWeightZn(weightData, {k, n}, x2StorageShape);
    } else {
        // transpose K-major (K, N) weights to the N-major (N, K) view.
        std::vector<uint8_t> weightNd(n * k, 0);
        for (int64_t i = 0; i < k; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                weightNd[j * k + i] = weightData[i * n + j];
            }
        }
        weightZn = weightNd;
    }

    void* x1DeviceAddr = nullptr;
    void* x2DeviceAddr = nullptr;
    void* x1ScaleDeviceAddr = nullptr;
    void* x2ScaleDeviceAddr = nullptr;
    void* outDeviceAddr = nullptr;
    aclTensor* x1 = nullptr;
    aclTensor* x2 = nullptr;
    aclTensor* x1Scale = nullptr;
    aclTensor* x2Scale = nullptr;
    aclTensor* out = nullptr;

    auto ret = CreateAclTensor(x1Data.data(), x1Data.size(), x1Shape, x1Strides, x1Shape, ACL_FLOAT8_E4M3FN,
                               ACL_FORMAT_ND, &x1DeviceAddr, &x1);
    std::unique_ptr<void, aclError (*)(void*)> x1DeviceAddrPtr(x1DeviceAddr, aclrtFree);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x1Ptr(x1, aclDestroyTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(weightZn.data(), weightZn.size(), x2ViewShape, x2Strides, x2StorageShape,
                          ACL_FLOAT8_E4M3FN, x2Format, &x2DeviceAddr, &x2);
    std::unique_ptr<void, aclError (*)(void*)> x2DeviceAddrPtr(x2DeviceAddr, aclrtFree);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x2Ptr(x2, aclDestroyTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> x1ScaleStorage = x1ScaleShape;
    aclFormat x1ScaleFormat = ACL_FORMAT_ND;
    if (scaleAFormatNz) {
        x1ScaleStorage = {CEIL_DIV(m, 16), scaleK, 16, 2};
        x1ScaleFormat = ACL_FORMAT_FRACTAL_NZ;
    }
    ret = CreateAclTensor(x1ScaleData.data(), x1ScaleData.size(),
                          scaleAFormatNz ? std::vector<int64_t>{m, scaleK, 2} : x1ScaleShape,
                          scaleAFormatNz ? std::vector<int64_t>{} : x1ScaleStrides, x1ScaleStorage,
                          ACL_FLOAT8_E8M0, x1ScaleFormat, &x1ScaleDeviceAddr, &x1Scale);
    std::unique_ptr<void, aclError (*)(void*)> x1ScaleDeviceAddrPtr(x1ScaleDeviceAddr, aclrtFree);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x1ScalePtr(x1Scale, aclDestroyTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> x2ScaleView = x2ScaleShape;
    std::vector<int64_t> x2ScaleStridesEff = x2ScaleStrides;
    std::vector<int64_t> x2ScaleStorage = x2ScaleShape;
    aclFormat x2ScaleFormat = ACL_FORMAT_ND;
    if (scaleBFormatNz) {
        // canonical scaleB NZ: origin/view [Kg, N, 2], storage (ceil(N/16), Kg, 16, 2)
        x2ScaleView = scaleBViewXFirst ? std::vector<int64_t>{n, scaleK, 2} : std::vector<int64_t>{scaleK, n, 2};
        x2ScaleStridesEff = {};
        x2ScaleStorage = {CEIL_DIV(n, 16), scaleK, 16, 2};
        x2ScaleFormat = ACL_FORMAT_FRACTAL_NZ;
    }
    ret = CreateAclTensor(x2ScaleData.data(), x2ScaleData.size(), x2ScaleView, x2ScaleStridesEff, x2ScaleStorage,
                          ACL_FLOAT8_E8M0, x2ScaleFormat, &x2ScaleDeviceAddr, &x2Scale);
    std::unique_ptr<void, aclError (*)(void*)> x2ScaleDeviceAddrPtr(x2ScaleDeviceAddr, aclrtFree);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> x2ScalePtr(x2Scale, aclDestroyTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(resultData.data(), resultData.size() * sizeof(uint16_t), outShape, outStrides, outShape,
                          ACL_BF16, ACL_FORMAT_ND, &outDeviceAddr, &out);
    std::unique_ptr<void, aclError (*)(void*)> outDeviceAddrPtr(outDeviceAddr, aclrtFree);
    std::unique_ptr<aclTensor, aclnnStatus (*)(const aclTensor*)> outPtr(out, aclDestroyTensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnQuantMatmulV5GetWorkspaceSize(x1, x2, x1Scale, x2Scale, nullptr, nullptr, nullptr, nullptr, nullptr,
                                             transposeX1, transposeX2, kGroupSize, out, &workspaceSize, &executor);
    if (expectFailure) {
        CHECK_RET(ret == ACLNN_ERR_PARAM_INVALID,
                  LOG_PRINT("negative case expect ACLNN_ERR_PARAM_INVALID, but got. ERROR: %d\n", ret);
                  return ACL_ERROR_FAILURE);
        LOG_PRINT("  [PASS] negative case rejected with ACLNN_ERR_PARAM_INVALID as expected.\n");
        return ACL_SUCCESS;
    }
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMatmulV5GetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    void* workspaceAddr = nullptr;
    std::unique_ptr<void, aclError (*)(void*)> workspaceAddrPtr(nullptr, aclrtFree);
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
        workspaceAddrPtr.reset(workspaceAddr);
    }
    ret = aclnnQuantMatmulV5(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnQuantMatmulV5 failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
                      resultData.size() * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return ret);
    return ACL_SUCCESS;
}

// CPU golden: fp32 matmul of (A * scaleA) x (W * scaleB), scaleA = 2.0, scaleB = 1.0.
void BuildGolden(int64_t m, int64_t k, int64_t n, const std::vector<uint8_t>& x1Data,
                 const std::vector<uint8_t>& weightData, std::vector<float>& golden)
{
    golden.assign(m * n, 0.0f);
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int64_t p = 0; p < k; ++p) {
                float a = static_cast<float>(op::Float8E4M3FN(x1Data[i * k + p], op::Float8E4M3FN::FromBits()));
                float w = static_cast<float>(op::Float8E4M3FN(weightData[p * n + j], op::Float8E4M3FN::FromBits()));
                sum += a * 2.0f * w;
            }
            golden[i * n + j] = sum;
        }
    }
}

// CPU golden for the scale-format matrix: fp32 matmul of (A * 2) x (W * 2^eB), where the scaleB
// exponent eB is the per-(n, k/64, (k%64)/32) pattern used to build the scale data. The k-th
// element of a row consumes scaleB[n][k / 64][(k % 64) / 32] as per the MX [X, Kg, 2] contract.
void BuildGoldenScaleB(int64_t m, int64_t k, int64_t n, const std::vector<uint8_t>& x1Data,
                       const std::vector<uint8_t>& weightData, std::vector<float>& golden)
{
    golden.assign(m * n, 0.0f);
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int64_t p = 0; p < k; ++p) {
                float a = static_cast<float>(op::Float8E4M3FN(x1Data[i * k + p], op::Float8E4M3FN::FromBits()));
                float w = static_cast<float>(op::Float8E4M3FN(weightData[p * n + j], op::Float8E4M3FN::FromBits()));
                float sB = static_cast<float>(1 << ScaleBExp(j, p / 64, (p % 64) / 32));
                sum += a * 2.0f * w * sB;
            }
            golden[i * n + j] = sum;
        }
    }
}

struct CompareStat {
    double maxAbs = 0.0;
    double maxRel = 0.0;
};

// Compare bf16 results against the fp32 golden (relErr normalized by max(1, |exp|)).
CompareStat CompareToGolden(const std::vector<uint16_t>& result, const std::vector<float>& golden, double relTol,
                            double absTol, bool& matched)
{
    CompareStat stat;
    matched = true;
    for (size_t i = 0; i < result.size(); ++i) {
        float act = Bf16ToFloat(result[i]);
        float exp = golden[i];
        double absErr = std::fabs(static_cast<double>(act) - static_cast<double>(exp));
        double relErr = absErr / std::max(1.0, std::fabs(static_cast<double>(exp)));
        stat.maxAbs = std::max(stat.maxAbs, absErr);
        stat.maxRel = std::max(stat.maxRel, relErr);
        if (relErr > relTol && absErr > absTol) {
            matched = false;
        }
    }
    return stat;
}

int RunShape(aclrtStream stream, int64_t m, int64_t k, int64_t n)
{
    LOG_PRINT("scaleAB weight-NZ case: M=%ld K=%ld N=%ld\n", m, k, n);
    int64_t scaleK = CEIL_DIV(k, 64);

    std::vector<uint8_t> x1Data(m * k, 0);
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < k; ++j) {
            x1Data[i * k + j] = FloatToE4M3(PatternValue(i, j, 1));
        }
    }
    std::vector<uint8_t> weightData(k * n, 0);
    for (int64_t i = 0; i < k; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            weightData[i * n + j] = FloatToE4M3(PatternValue(i, j, 2));
        }
    }
    std::vector<uint8_t> x1ScaleData(m * scaleK * 2, kScaleTwo);
    std::vector<uint8_t> x2ScaleData(n * scaleK * 2, kScaleOne);

    std::vector<uint16_t> ndResult(m * n, 0);
    std::vector<uint16_t> nzResult(m * n, 0);

    auto ret = RunCase(stream, m, k, n, false, true, x1Data, weightData, x1ScaleData, x2ScaleData, {}, ndResult);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("RunCase ND failed. ERROR: %d\n", ret); return ret);
    ret = RunCase(stream, m, k, n, true, true, x1Data, weightData, x1ScaleData, x2ScaleData, {}, nzResult);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("RunCase NZ failed. ERROR: %d\n", ret); return ret);

    std::vector<float> golden;
    BuildGolden(m, k, n, x1Data, weightData, golden);

    int64_t ndBitDiff = 0;
    int64_t nzBitDiff = 0;
    double ndMaxRel = 0.0;
    double ndMaxAbs = 0.0;
    double nzMaxRel = 0.0;
    double nzMaxAbs = 0.0;
    for (int64_t i = 0; i < m * n; ++i) {
        ndBitDiff += (ndResult[i] != nzResult[i]) ? 1 : 0;
        auto Stat = [&](const std::vector<uint16_t>& res, double& maxRel, double& maxAbs) {
            float act = Bf16ToFloat(res[i]);
            float exp = golden[i];
            float absErr = std::fabs(act - exp);
            float relErr = absErr / std::max(1.0f, std::fabs(exp));
            maxRel = std::max(maxRel, static_cast<double>(relErr));
            maxAbs = std::max(maxAbs, static_cast<double>(absErr));
        };
        Stat(ndResult, ndMaxRel, ndMaxAbs);
        Stat(nzResult, nzMaxRel, nzMaxAbs);
    }

    LOG_PRINT("  ND run: max abs err = %e, max rel err = %e\n", ndMaxAbs, ndMaxRel);
    LOG_PRINT("  NZ run: max abs err = %e, max rel err = %e\n", nzMaxAbs, nzMaxRel);
    LOG_PRINT("  ND vs NZ bit-diff: %ld / %ld\n", ndBitDiff, m * n);
    constexpr double kRelTol = 1e-2;
    constexpr double kAbsTol = 1e-1;
    if (ndMaxRel > kRelTol || ndMaxAbs > kAbsTol || nzMaxRel > kRelTol || nzMaxAbs > kAbsTol) {
        LOG_PRINT("  [FAIL] tolerance check failed (rel tol %e, abs tol %e)\n", kRelTol, kAbsTol);
        return ACL_ERROR_FAILURE;
    }
    LOG_PRINT("  [PASS] tolerance check passed (rel tol %e, abs tol %e)\n", kRelTol, kAbsTol);
    return ACL_SUCCESS;
}

int RunNegativeCases(aclrtStream stream, int64_t m, int64_t k, int64_t n)
{
    LOG_PRINT("scaleAB weight-NZ negative cases: M=%ld K=%ld N=%ld\n", m, k, n);
    int64_t scaleK = CEIL_DIV(k, 64);

    std::vector<uint8_t> x1Data(m * k, 0);
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < k; ++j) {
            x1Data[i * k + j] = FloatToE4M3(PatternValue(i, j, 1));
        }
    }
    std::vector<uint8_t> weightData(k * n, 0);
    for (int64_t i = 0; i < k; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            weightData[i * n + j] = FloatToE4M3(PatternValue(i, j, 2));
        }
    }
    std::vector<uint8_t> x1ScaleData(m * scaleK * 2, kScaleTwo);
    std::vector<uint8_t> x2ScaleData(n * scaleK * 2, kScaleOne);
    std::vector<uint16_t> result(m * n, 0);

    // 1. NZ weight with transposeX2 = false must be rejected.
    LOG_PRINT("  [neg-1] NZ weight + transposeX2=false:\n");
    auto ret = RunCase(stream, m, k, n, true, false, x1Data, weightData, x1ScaleData, x2ScaleData, {}, result, true);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    // 2. NZ weight with non-canonical storage shape must be rejected.
    LOG_PRINT("  [neg-2] NZ weight + wrong k1 storage shape:\n");
    std::vector<int64_t> badStorage = {CEIL_DIV(k, 32) + 1, CEIL_DIV(n, 16), 16, 32};
    ret = RunCase(stream, m, k, n, true, true, x1Data, weightData, x1ScaleData, x2ScaleData, badStorage, result, true);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    return ACL_SUCCESS;
}

// scaleB ND/NZ format-distinction matrix:
//   a.  scaleB ND (canonical bytes)          -> success + golden match
//   b.  scaleB NZ (canonical NZ bytes)       -> success + golden match
//   c1. NZ bytes declared ND                 -> runs but deviates from golden (format distinction)
//   c2. ND bytes declared NZ                 -> runs but deviates from golden (format distinction)
//   d1. x1Scale FRACTAL_NZ                   -> rejected with ACLNN_ERR_PARAM_INVALID
//   d2. scaleB NZ with ND weight             -> rejected with ACLNN_ERR_PARAM_INVALID
//   d3. scaleB NZ with X-first view [N,Kg,2] -> rejected with ACLNN_ERR_PARAM_INVALID
int RunScaleFormatMatrix(aclrtStream stream, int64_t m, int64_t k, int64_t n)
{
    LOG_PRINT("scaleB format matrix (aclnn): M=%ld K=%ld N=%ld\n", m, k, n);
    const int64_t kg = CEIL_DIV(k, 64);
    constexpr double kRelTol = 1e-2;
    constexpr double kAbsTol = 1e-1;

    std::vector<uint8_t> x1Data(m * k, 0);
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < k; ++j) {
            x1Data[i * k + j] = FloatToE4M3(PatternValue(i, j, 1));
        }
    }
    std::vector<uint8_t> weightData(k * n, 0);
    for (int64_t i = 0; i < k; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            weightData[i * n + j] = FloatToE4M3(PatternValue(i, j, 2));
        }
    }
    std::vector<uint8_t> x1ScaleData(m * kg * 2, kScaleTwo); // scaleA = 2 (ND, uniform)
    const std::vector<uint8_t> scaleBNd = BuildScaleNdBytes(n, kg, ScaleBExp);
    const std::vector<uint8_t> scaleBNz = BuildScaleNz(scaleBNd, n, kg);

    std::vector<float> golden;
    BuildGoldenScaleB(m, k, n, x1Data, weightData, golden);

    std::vector<uint16_t> result(m * n, 0);
    bool matched = false;
    int ret = 0;

    // a) scaleB ND + weight NZ
    ret = RunCase(stream, m, k, n, true, true, x1Data, weightData, x1ScaleData, scaleBNd, {}, result);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  [FAIL a] scaleB ND execution failed. ERROR: %d\n", ret); return ret);
    CompareStat statNd = CompareToGolden(result, golden, kRelTol, kAbsTol, matched);
    CHECK_RET(matched, LOG_PRINT("  [FAIL a] scaleB ND result mismatches golden (maxAbs=%e maxRel=%e)\n",
                                 statNd.maxAbs, statNd.maxRel); return ACL_ERROR_FAILURE);
    LOG_PRINT("  [PASS a] scaleB ND + weight NZ matches golden (maxAbs=%e maxRel=%e)\n", statNd.maxAbs, statNd.maxRel);

    // b) scaleB NZ (canonical) + weight NZ
    std::vector<uint16_t> nzResult(m * n, 0);
    ret = RunCase(stream, m, k, n, true, true, x1Data, weightData, x1ScaleData, scaleBNz, {}, nzResult, false, true);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  [FAIL b] scaleB NZ execution failed. ERROR: %d\n", ret); return ret);
    CompareStat statNz = CompareToGolden(nzResult, golden, kRelTol, kAbsTol, matched);
    CHECK_RET(matched, LOG_PRINT("  [FAIL b] scaleB NZ result mismatches golden (maxAbs=%e maxRel=%e)\n",
                                 statNz.maxAbs, statNz.maxRel); return ACL_ERROR_FAILURE);
    LOG_PRINT("  [PASS b] scaleB NZ (origin [Kg,N,2], storage (N1,Kg,16,2)) matches golden "
              "(maxAbs=%e maxRel=%e)\n", statNz.maxAbs, statNz.maxRel);
    int64_t bitDiff = 0;
    for (int64_t i = 0; i < m * n; ++i) {
        bitDiff += (result[i] != nzResult[i]) ? 1 : 0;
    }
    LOG_PRINT("  [INFO] ND vs NZ run bit-diff: %ld / %ld\n", bitDiff, m * n);

    // c1) NZ-packed bytes declared as ND (format mis-declaration)
    std::vector<uint16_t> misDeclared(m * n, 0);
    ret = RunCase(stream, m, k, n, true, true, x1Data, weightData, x1ScaleData, scaleBNz, {}, misDeclared);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  [FAIL c1] execution failed. ERROR: %d\n", ret); return ret);
    CompareStat statC1 = CompareToGolden(misDeclared, golden, kRelTol, kAbsTol, matched);
    CHECK_RET(!matched, LOG_PRINT("  [FAIL c1] NZ bytes declared ND still matched golden -> format "
                                  "distinction not effective! (maxAbs=%e maxRel=%e)\n",
                                  statC1.maxAbs, statC1.maxRel); return ACL_ERROR_FAILURE);
    LOG_PRINT("  [PASS c1] NZ bytes declared ND deviates from golden (maxAbs=%e maxRel=%e)\n",
              statC1.maxAbs, statC1.maxRel);

    // c2) ND-packed bytes declared as NZ (reverse mis-declaration)
    ret = RunCase(stream, m, k, n, true, true, x1Data, weightData, x1ScaleData, scaleBNd, {}, misDeclared, false, true);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  [FAIL c2] execution failed. ERROR: %d\n", ret); return ret);
    CompareStat statC2 = CompareToGolden(misDeclared, golden, kRelTol, kAbsTol, matched);
    CHECK_RET(!matched, LOG_PRINT("  [FAIL c2] ND bytes declared NZ still matched golden -> format "
                                  "distinction not effective! (maxAbs=%e maxRel=%e)\n",
                                  statC2.maxAbs, statC2.maxRel); return ACL_ERROR_FAILURE);
    LOG_PRINT("  [PASS c2] ND bytes declared NZ deviates from golden (maxAbs=%e maxRel=%e)\n",
              statC2.maxAbs, statC2.maxRel);

    // d1) x1Scale FRACTAL_NZ must be rejected (scaleA stays ND)
    std::vector<uint8_t> scaleANz = BuildScaleNz(x1ScaleData, m, kg);
    ret = RunCase(stream, m, k, n, true, true, x1Data, weightData, scaleANz, scaleBNd, {}, result, true, false, true);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  [FAIL d1] x1Scale NZ was not rejected. ERROR: %d\n", ret); return ret);
    LOG_PRINT("  [PASS d1] x1Scale FRACTAL_NZ rejected with ACLNN_ERR_PARAM_INVALID\n");

    // d2) scaleB NZ requires a FRACTAL_NZ weight: ND weight must be rejected
    ret = RunCase(stream, m, k, n, false, true, x1Data, weightData, x1ScaleData, scaleBNz, {}, result, true, true);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  [FAIL d2] scaleB NZ + ND weight was not rejected. ERROR: %d\n", ret);
              return ret);
    LOG_PRINT("  [PASS d2] scaleB NZ + ND weight rejected with ACLNN_ERR_PARAM_INVALID\n");

    // d3) scaleB NZ view must be the canonical [Kg, N, 2] (axes fixed, not swapped by transpose)
    ret = RunCase(stream, m, k, n, true, true, x1Data, weightData, x1ScaleData, scaleBNz, {}, result, true, true,
                  false, true);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  [FAIL d3] scaleB NZ X-first view was not rejected. ERROR: %d\n", ret);
              return ret);
    LOG_PRINT("  [PASS d3] scaleB NZ with X-first view [N,Kg,2] rejected with ACLNN_ERR_PARAM_INVALID\n");
    return ACL_SUCCESS;
}

int AclnnQuantMatmulV5ScaleAbWeightNzTest(int32_t deviceId, aclrtStream& stream)
{
    const std::vector<std::vector<int64_t>> shapes = {
        {64, 256, 64},          // small
        {256, 512, 128},        // medium
        {1024, 1024, 1024},     // large (the CPU golden is O(M*N*K); 2048x4096x4096 would take ~1.5h)
    };
    for (const auto& shape : shapes) {
        ret = RunShape(stream, shape[0], shape[1], shape[2]);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("RunShape failed. ERROR: %d\n", ret); return ret);
    }

    ret = RunNegativeCases(stream, 256, 512, 128);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("RunNegativeCases failed. ERROR: %d\n", ret); return ret);

    const std::vector<std::vector<int64_t>> matrixShapes = {
        {64, 256, 64},
        {256, 512, 128},
    };
    for (const auto& shape : matrixShapes) {
        ret = RunScaleFormatMatrix(stream, shape[0], shape[1], shape[2]);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("RunScaleFormatMatrix failed. ERROR: %d\n", ret); return ret);
    }
    return ACL_SUCCESS;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考acl API手册
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    ret = AclnnQuantMatmulV5ScaleAbWeightNzTest(deviceId, stream);
    CHECK_FREE_RET(ret == ACL_SUCCESS, LOG_PRINT("AclnnQuantMatmulV5ScaleAbWeightNzTest failed. ERROR: %d\n", ret);
                   return ret);

    Finalize(deviceId, stream);
    return 0;
}
