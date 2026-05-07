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

/**
 * @file test_aclnn_confusion_mul_grad.cpp
 * @brief ConfusionMulGrad 算子 aclnn 两段式调用示例
 *
 * 公式：output0 = input0 * input1
 *      output1 = reduce_sum(input1 * input2, axes, keep_dims)  [TBE 语义]
 *
 * 当前 kernel 仅计算 output0；output1 形状取决于 axes/keep_dims，留给上层 wrapper。
 * 本示例只验证 output0 = input0 * input1 的精度。
 */

#include <iostream>
#include <memory>
#include <vector>
#include <cstring>
#include <cmath>
#include "acl/acl.h"
#include "aclnn_confusion_mul_grad.h"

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

struct AclTensorDeleter {
    void operator()(aclTensor* p) const { if (p != nullptr) { aclDestroyTensor(p); } }
};
struct AclIntArrayDeleter {
    void operator()(aclIntArray* p) const { if (p != nullptr) { aclDestroyIntArray(p); } }
};
struct DeviceMemDeleter {
    void operator()(void* p) const { if (p != nullptr) { aclrtFree(p); } }
};
struct StreamDeleter {
    void operator()(aclrtStream s) const { if (s != nullptr) { aclrtDestroyStream(s); } }
};
using AclTensorPtr   = std::unique_ptr<aclTensor, AclTensorDeleter>;
using AclIntArrayPtr = std::unique_ptr<aclIntArray, AclIntArrayDeleter>;
using DeviceMemPtr   = std::unique_ptr<void, DeviceMemDeleter>;
using StreamPtr      = std::unique_ptr<std::remove_pointer_t<aclrtStream>, StreamDeleter>;

struct AclDeviceGuard {
    int32_t deviceId{-1};
    bool aclInitOk{false};
    ~AclDeviceGuard()
    {
        if (deviceId >= 0) {
            aclrtResetDevice(deviceId);
        }
        if (aclInitOk) {
            aclFinalize();
        }
    }
};

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

template <typename T>
int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, DeviceMemPtr& deviceAddr,
    aclDataType dataType, AclTensorPtr& tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    void* rawAddr = nullptr;
    auto ret = aclrtMalloc(&rawAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    deviceAddr.reset(rawAddr);

    ret = aclrtMemcpy(rawAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    aclTensor* rawTensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
        shape.data(), shape.size(), rawAddr);
    CHECK_RET(rawTensor != nullptr, LOG_PRINT("aclCreateTensor returned nullptr\n"); return -1);
    tensor.reset(rawTensor);
    return 0;
}

int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

struct CaseResult {
    const char* name;
    int status;          // 0 = PASS, !=0 = FAIL
    float maxAbsErr;
};

static int RunCase(const char* name,
                   const std::vector<int64_t>& shape,
                   const std::vector<float>& input0,
                   const std::vector<float>& input1,
                   const std::vector<float>& input2,
                   const std::vector<int64_t>& axes,
                   bool keepDims,
                   aclrtStream stream,
                   CaseResult& result)
{
    result.name = name;
    result.status = -1;
    result.maxAbsErr = -1.0f;

    AclTensorPtr in0, in1, in2;
    DeviceMemPtr in0Dev, in1Dev, in2Dev;
    auto ret = CreateAclTensor(input0, shape, in0Dev, aclDataType::ACL_FLOAT, in0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(input1, shape, in1Dev, aclDataType::ACL_FLOAT, in1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(input2, shape, in2Dev, aclDataType::ACL_FLOAT, in2);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    int64_t total = GetShapeSize(shape);
    std::vector<float> out0Host(total, 0.0f);
    std::vector<float> out1Host(1, 0.0f);
    std::vector<int64_t> out1Shape = {1};

    AclTensorPtr out0, out1;
    DeviceMemPtr out0Dev, out1Dev;
    ret = CreateAclTensor(out0Host, shape, out0Dev, aclDataType::ACL_FLOAT, out0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(out1Host, out1Shape, out1Dev, aclDataType::ACL_FLOAT, out1);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    AclIntArrayPtr axesArr;
    aclIntArray* rawAxes = nullptr;
    if (!axes.empty()) {
        rawAxes = aclCreateIntArray(axes.data(), axes.size());
        CHECK_RET(rawAxes != nullptr, LOG_PRINT("aclCreateIntArray failed\n"); return -1);
        axesArr.reset(rawAxes);
    }

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnConfusionMulGradGetWorkspaceSize(
        in0.get(), in1.get(), in2.get(),
        axesArr.get(), keepDims,
        out0.get(), out1.get(),
        &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] aclnnConfusionMulGradGetWorkspaceSize failed. ERROR: %d\n", name, ret); return ret);

    DeviceMemPtr wsAddr;
    if (workspaceSize > 0) {
        void* rawWs = nullptr;
        ret = aclrtMalloc(&rawWs, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("[%s] alloc workspace failed. ERROR: %d\n", name, ret); return ret);
        wsAddr.reset(rawWs);
    }

    ret = aclnnConfusionMulGrad(wsAddr.get(), workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] aclnnConfusionMulGrad failed. ERROR: %d\n", name, ret); return ret);

    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] aclrtSynchronizeStream failed. ERROR: %d\n", name, ret); return ret);

    std::vector<float> got(total, 0.0f);
    ret = aclrtMemcpy(got.data(), got.size() * sizeof(float),
                      out0Dev.get(), total * sizeof(float),
                      ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("[%s] copy result D2H failed. ERROR: %d\n", name, ret); return ret);

    float maxErr = 0.0f;
    for (int64_t i = 0; i < total; i++) {
        float expect = input0[i] * input1[i];
        float err = std::fabs(got[i] - expect);
        if (err > maxErr) { maxErr = err; }
    }
    result.maxAbsErr = maxErr;
    result.status = (maxErr <= 1e-5f) ? 0 : 1;
    LOG_PRINT("[%s] %s  total=%ld  max_abs_err=%.3e\n",
              (result.status == 0 ? "PASS" : "FAIL"),
              name, (long)total, maxErr);
    return 0;
}

int main()
{
    AclDeviceGuard aclGuard;
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    aclGuard.aclInitOk = true;

    int32_t deviceId = 0;
    aclrtStream rawStream = nullptr;
    ret = Init(deviceId, &rawStream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
    aclGuard.deviceId = deviceId;
    StreamPtr stream(rawStream);

    std::vector<CaseResult> results;

    {
        std::vector<int64_t> shape = {4, 4};
        std::vector<float> a(16), b(16), c(16);
        for (int i = 0; i < 16; i++) {
            a[i] = static_cast<float>(i) * 0.5f - 3.0f;
            b[i] = static_cast<float>(i) - 7.0f;
            c[i] = static_cast<float>(i) * 0.25f;
        }
        CaseResult r;
        RunCase("small_4x4_axes_-1", shape, a, b, c, {-1}, false, stream.get(), r);
        results.push_back(r);
    }

    {
        std::vector<int64_t> shape = {64};
        std::vector<float> a(64), b(64), c(64);
        for (int i = 0; i < 64; i++) {
            a[i] = static_cast<float>(i % 7) * 0.3f;
            b[i] = static_cast<float>((i + 3) % 11) * 0.7f - 1.0f;
            c[i] = static_cast<float>(i) * 0.1f;
        }
        CaseResult r;
        RunCase("vec_64_axes_0", shape, a, b, c, {0}, false, stream.get(), r);
        results.push_back(r);
    }

    {
        std::vector<int64_t> shape = {3, 17};
        std::vector<float> a(51), b(51), c(51);
        for (int i = 0; i < 51; i++) {
            a[i] = static_cast<float>(i) * 0.13f - 1.0f;
            b[i] = static_cast<float>(i) * 0.07f + 0.5f;
            c[i] = static_cast<float>(i % 5) * 0.2f;
        }
        CaseResult r;
        RunCase("non_aligned_3x17", shape, a, b, c, {-1}, true, stream.get(), r);
        results.push_back(r);
    }

    {
        std::vector<int64_t> shape = {2, 8, 16};
        int64_t total = 2 * 8 * 16;
        std::vector<float> a(total), b(total), c(total);
        for (int64_t i = 0; i < total; i++) {
            a[i] = std::sin(static_cast<float>(i) * 0.01f);
            b[i] = std::cos(static_cast<float>(i) * 0.013f);
            c[i] = static_cast<float>(i % 31) * 0.1f;
        }
        CaseResult r;
        RunCase("3d_2x8x16_axes_0_2", shape, a, b, c, {0, 2}, false, stream.get(), r);
        results.push_back(r);
    }

    {
        std::vector<int64_t> shape = {1024};
        std::vector<float> a(1024), b(1024), c(1024);
        for (int i = 0; i < 1024; i++) {
            a[i] = static_cast<float>(i % 13) * 0.2f - 1.0f;
            b[i] = static_cast<float>((i * 3) % 17) * 0.3f;
            c[i] = static_cast<float>(i % 7) * 0.05f;
        }
        CaseResult r;
        RunCase("large_1024_axes_-1", shape, a, b, c, {-1}, false, stream.get(), r);
        results.push_back(r);
    }

    int passCount = 0;
    int totalCount = static_cast<int>(results.size());
    for (auto& r : results) {
        if (r.status == 0) { passCount++; }
    }
    LOG_PRINT("\n=== SUMMARY ===\n");
    LOG_PRINT("Result: %d/%d PASS\n", passCount, totalCount);
    float maxAcrossCases = 0.0f;
    for (auto& r : results) {
        if (r.maxAbsErr > maxAcrossCases) { maxAcrossCases = r.maxAbsErr; }
    }
    LOG_PRINT("max_err across all cases: %.3e\n", maxAcrossCases);

    return (passCount == totalCount) ? 0 : 1;
}
