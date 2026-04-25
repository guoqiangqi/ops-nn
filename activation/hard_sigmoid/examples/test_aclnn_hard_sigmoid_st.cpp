/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <random>
#include <algorithm>
#include "acl/acl.h"
#include "aclnn_hard_sigmoid.h"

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

// ======================== Golden Function ========================
// HardSigmoid: y = min(max(x + 3, 0), 6) * (1/6) = clamp(x * 1/6 + 0.5, 0, 1)
static float HardSigmoidGolden(float x)
{
    float val = x + 3.0f;
    val = (val > 0.0f) ? val : 0.0f;   // max(val, 0)
    val = (val < 6.0f) ? val : 6.0f;   // min(val, 6)
    return val * (1.0f / 6.0f);
}

// ======================== Test Case ========================
struct TestCase {
    std::string name;
    std::vector<int64_t> shape;
    aclDataType dtype;    // input dtype
    aclDataType outDtype; // output dtype
    std::vector<float> inputFloat; // always store as float32 for golden computation
};

static std::vector<float> MakeArange(int64_t n, float start, float step)
{
    std::vector<float> v(n);
    for (int64_t i = 0; i < n; i++) {
        v[i] = start + i * step;
    }
    return v;
}

static std::vector<float> MakeUniform(int64_t n, float lo, float hi, unsigned seed)
{
    std::vector<float> v(n);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (int64_t i = 0; i < n; i++) {
        v[i] = dist(gen);
    }
    return v;
}

static std::vector<TestCase> BuildTestCases()
{
    std::vector<TestCase> cases;

    // FP32 cases
    cases.push_back({"fp32_basic_2x4", {2, 4},
        ACL_FLOAT, ACL_FLOAT, MakeArange(8, -6.0f, 1.5f)});
    cases.push_back({"fp32_boundary_values", {10},
        ACL_FLOAT, ACL_FLOAT,
        {-10.0f, -3.0f, -2.999f, -0.001f, 0.0f, 0.001f, 2.999f, 3.0f, 3.001f, 10.0f}});
    cases.push_back({"fp32_4d_1x3x32x32", {1, 3, 32, 32},
        ACL_FLOAT, ACL_FLOAT, MakeUniform(3072, -5.0f, 5.0f, 456)});

    // FP16 cases
    cases.push_back({"fp16_basic_2x4", {2, 4},
        ACL_FLOAT16, ACL_FLOAT16, MakeArange(8, -4.0f, 1.0f)});
    cases.push_back({"fp16_boundary_values", {8},
        ACL_FLOAT16, ACL_FLOAT16,
        {-10.0f, -3.0f, 0.0f, 0.001f, 2.999f, 3.0f, 3.001f, 10.0f}});

    // BF16 cases
    cases.push_back({"bf16_basic_2x4", {2, 4},
        ACL_BF16, ACL_BF16, MakeArange(8, -4.0f, 1.0f)});
    cases.push_back({"bf16_boundary_values", {8},
        ACL_BF16, ACL_BF16,
        {-10.0f, -3.0f, 0.0f, 0.001f, 2.999f, 3.0f, 3.001f, 10.0f}});

    return cases;
}

// ======================== Helper Functions ========================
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

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
    aclDataType dataType, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
        shape.data(), shape.size(), *deviceAddr);
    return 0;
}

// Convert float data to target dtype for device
static std::vector<uint16_t> FloatToHalf(const std::vector<float>& data)
{
    std::vector<uint16_t> result(data.size());
    for (size_t i = 0; i < data.size(); i++) {
        float f = data[i];
        uint32_t x = *reinterpret_cast<const uint32_t*>(&f);
        uint32_t sign = (x >> 16) & 0x8000;
        int32_t exp = ((x >> 23) & 0xff) - 127;
        uint32_t mant = x & 0x7fffff;

        if (exp == 128) {
            // Inf or NaN
            result[i] = static_cast<uint16_t>(sign | 0x7c00 | (mant ? 0x200 : 0));
        } else if (exp > 15) {
            // Overflow → Inf
            result[i] = static_cast<uint16_t>(sign | 0x7c00);
        } else if (exp >= -14) {
            // Normal float16
            uint16_t h_exp = static_cast<uint16_t>((exp + 15) << 10);
            uint16_t h_mant = static_cast<uint16_t>(mant >> 13);
            result[i] = static_cast<uint16_t>(sign | h_exp | h_mant);
        } else {
            // Underflow → zero
            result[i] = static_cast<uint16_t>(sign);
        }
    }
    return result;
}

static std::vector<uint16_t> FloatToBf16(const std::vector<float>& data)
{
    std::vector<uint16_t> result(data.size());
    for (size_t i = 0; i < data.size(); i++) {
        uint32_t f = *reinterpret_cast<const uint32_t*>(&data[i]);
        result[i] = static_cast<uint16_t>(f >> 16);
    }
    return result;
}

static float HalfToFloat(uint16_t h)
{
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;

    if (exp == 0) {
        if (mant == 0) {
            // Zero
            uint32_t f = sign;
            return *reinterpret_cast<float*>(&f);
        } else {
            // Denormal float16 → normal float32
            exp = 1;
            while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
            mant &= 0x3ff;
            uint32_t f = sign | ((exp + 112) << 23) | (mant << 13);
            return *reinterpret_cast<float*>(&f);
        }
    } else if (exp == 31) {
        // Inf or NaN
        uint32_t f = sign | 0x7f800000 | (mant << 13);
        return *reinterpret_cast<float*>(&f);
    } else {
        // Normal
        uint32_t f = sign | ((exp + 112) << 23) | (mant << 13);
        return *reinterpret_cast<float*>(&f);
    }
}

static float Bf16ToFloat(uint16_t b)
{
    uint32_t f = static_cast<uint32_t>(b) << 16;
    return *reinterpret_cast<float*>(&f);
}

// ======================== Main ========================
int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    auto testCases = BuildTestCases();
    int passCount = 0;
    int failCount = 0;

    LOG_PRINT("========== HardSigmoid Simulation Test ==========\n");
    LOG_PRINT("Total test cases: %zu\n\n", testCases.size());

    for (size_t caseIdx = 0; caseIdx < testCases.size(); caseIdx++) {
        auto& tc = testCases[caseIdx];
        int64_t totalElements = GetShapeSize(tc.shape);
        LOG_PRINT("[CASE %zu] %s  shape=[", caseIdx + 1, tc.name.c_str());
        for (size_t d = 0; d < tc.shape.size(); d++) {
            LOG_PRINT("%s%ld", (d > 0 ? "," : ""), tc.shape[d]);
        }
        LOG_PRINT("]  dtype=%s\n",
            tc.dtype == ACL_FLOAT ? "FP32" :
            tc.dtype == ACL_FLOAT16 ? "FP16" : "BF16");

        // Create input tensor
        aclTensor* inputTensor = nullptr;
        void* inputDeviceAddr = nullptr;

        if (tc.dtype == ACL_FLOAT) {
            ret = CreateAclTensor(tc.inputFloat, tc.shape, &inputDeviceAddr, tc.dtype, &inputTensor);
        } else if (tc.dtype == ACL_FLOAT16) {
            auto halfData = FloatToHalf(tc.inputFloat);
            ret = CreateAclTensor(halfData, tc.shape, &inputDeviceAddr, tc.dtype, &inputTensor);
        } else { // BF16
            auto bf16Data = FloatToBf16(tc.inputFloat);
            ret = CreateAclTensor(bf16Data, tc.shape, &inputDeviceAddr, tc.dtype, &inputTensor);
        }
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  CreateAclTensor input failed\n"); failCount++; continue);

        // Create output tensor
        aclTensor* outputTensor = nullptr;
        void* outputDeviceAddr = nullptr;
        if (tc.outDtype == ACL_FLOAT) {
            std::vector<float> outData(totalElements, 0.0f);
            ret = CreateAclTensor(outData, tc.shape, &outputDeviceAddr, tc.outDtype, &outputTensor);
        } else if (tc.outDtype == ACL_FLOAT16) {
            std::vector<uint16_t> outData(totalElements, 0);
            ret = CreateAclTensor(outData, tc.shape, &outputDeviceAddr, tc.outDtype, &outputTensor);
        } else { // BF16
            std::vector<uint16_t> outData(totalElements, 0);
            ret = CreateAclTensor(outData, tc.shape, &outputDeviceAddr, tc.outDtype, &outputTensor);
        }
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  CreateAclTensor output failed\n"); failCount++; continue);

        // Call aclnnHardSigmoid
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        ret = aclnnHardSigmoidGetWorkspaceSize(inputTensor, outputTensor, &workspaceSize, &executor);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  aclnnHardSigmoidGetWorkspaceSize failed. ERROR: %d\n", ret);
            failCount++;
            aclDestroyTensor(inputTensor);
            aclDestroyTensor(outputTensor);
            aclrtFree(inputDeviceAddr);
            aclrtFree(outputDeviceAddr);
            continue;
        }

        void* workspaceAddr = nullptr;
        if (workspaceSize > 0) {
            ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  allocate workspace failed\n"); failCount++; continue);
        }

        ret = aclnnHardSigmoid(workspaceAddr, workspaceSize, executor, stream);
        if (ret != ACL_SUCCESS) {
            LOG_PRINT("  aclnnHardSigmoid failed. ERROR: %d\n", ret);
            failCount++;
            if (workspaceAddr) aclrtFree(workspaceAddr);
            aclDestroyTensor(inputTensor);
            aclDestroyTensor(outputTensor);
            aclrtFree(inputDeviceAddr);
            aclrtFree(outputDeviceAddr);
            continue;
        }

        ret = aclrtSynchronizeStream(stream);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  aclrtSynchronizeStream failed\n"); failCount++; continue);

        // Copy result back to host
        std::vector<float> resultData(totalElements);
        if (tc.outDtype == ACL_FLOAT) {
            ret = aclrtMemcpy(resultData.data(), totalElements * sizeof(float),
                outputDeviceAddr, totalElements * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        } else if (tc.outDtype == ACL_FLOAT16) {
            std::vector<uint16_t> halfResult(totalElements);
            ret = aclrtMemcpy(halfResult.data(), totalElements * sizeof(uint16_t),
                outputDeviceAddr, totalElements * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
            for (int64_t i = 0; i < totalElements; i++) {
                resultData[i] = HalfToFloat(halfResult[i]);
            }
        } else { // BF16
            std::vector<uint16_t> bf16Result(totalElements);
            ret = aclrtMemcpy(bf16Result.data(), totalElements * sizeof(uint16_t),
                outputDeviceAddr, totalElements * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST);
            for (int64_t i = 0; i < totalElements; i++) {
                resultData[i] = Bf16ToFloat(bf16Result[i]);
            }
        }

        // Compare with golden
        float maxAbsErr = 0.0f;
        float maxRelErr = 0.0f;
        double sumSqErr = 0.0;
        int64_t mismatchCount = 0;
        float tolAbs, tolRel;
        if (tc.dtype == ACL_FLOAT) {
            tolAbs = 1e-4f;
            tolRel = 1e-4f;
        } else if (tc.dtype == ACL_FLOAT16) {
            tolAbs = 1e-3f;
            tolRel = 1e-3f;
        } else { // BF16
            tolAbs = 1e-2f;
            tolRel = 1e-2f;
        }

        for (int64_t i = 0; i < totalElements; i++) {
            float golden = HardSigmoidGolden(tc.inputFloat[i]);
            float diff = std::fabs(resultData[i] - golden);
            float rel = (std::fabs(golden) > 1e-6f) ? diff / std::fabs(golden) : diff;
            maxAbsErr = std::max(maxAbsErr, diff);
            maxRelErr = std::max(maxRelErr, rel);
            sumSqErr += static_cast<double>(diff) * diff;
            if (diff > tolAbs && rel > tolRel) {
                mismatchCount++;
                if (mismatchCount <= 3) {
                    LOG_PRINT("    MISMATCH [%ld]: input=%.6f  golden=%.6f  actual=%.6f  abs_err=%.6e\n",
                              i, tc.inputFloat[i], golden, resultData[i], diff);
                }
            }
        }
        double rmse = std::sqrt(sumSqErr / totalElements);
        const char* status = (mismatchCount == 0) ? "PASS" : "FAIL";
        LOG_PRINT("  [%s] maxAbsErr=%.6e  maxRelErr=%.6e  rmse=%.6e  mismatches=%ld/%ld\n",
                  status, maxAbsErr, maxRelErr, rmse, mismatchCount, totalElements);

        if (mismatchCount == 0) {
            passCount++;
        } else {
            failCount++;
        }

        // Cleanup
        if (workspaceAddr) aclrtFree(workspaceAddr);
        aclDestroyTensor(inputTensor);
        aclDestroyTensor(outputTensor);
        aclrtFree(inputDeviceAddr);
        aclrtFree(outputDeviceAddr);
    }

    LOG_PRINT("\n========== Summary ==========\n");
    LOG_PRINT("Total: %zu  PASS: %d  FAIL: %d\n", testCases.size(), passCount, failCount);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return (failCount > 0) ? 1 : 0;
}
