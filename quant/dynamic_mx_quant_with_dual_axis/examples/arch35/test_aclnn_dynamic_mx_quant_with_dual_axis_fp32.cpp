/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

// 本样例演示 DynamicMxQuantWithDualAxis 的 FLOAT32 输入（FP8 E4M3FN，scale_alg=0）。
// 说明：fp32 输入支持全部目的类型（FLOAT8_E4M3FN/E5M2、FLOAT4_E2M1/E1M2）与各自合法的 scale_alg（0/1/2）。
#include <iostream>
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_dynamic_mx_quant_with_dual_axis_v2.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

static int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t n = 1;
    for (auto v : shape)
        n *= v;
    return n;
}

template <typename T>
static int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** devAddr,
                           aclDataType dt, aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(devAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemcpy(*devAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--)
        strides[i] = shape[i + 1] * strides[i + 1];
    *tensor = aclCreateTensor(shape.data(), shape.size(), dt, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                              shape.size(), *devAddr);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, return -1);
    CHECK_RET(aclrtSetDevice(deviceId) == ACL_SUCCESS, return -1);
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, return -1);

    // 输入 x: float32, shape [4, 64]
    std::vector<int64_t> xShape = {4, 64};
    std::vector<int64_t> yShape = {4, 64};
    std::vector<int64_t> s1Shape = {4, 1, 2};  // ceil(64/32)=2 -> 偶数pad/2=1, 末维2
    std::vector<int64_t> s2Shape = {1, 64, 2}; // ceil(4/32)=1 -> 偶数pad/2=1
    std::vector<float> xHost(GetShapeSize(xShape));
    for (size_t i = 0; i < xHost.size(); i++)
        xHost[i] = 6.0f - 0.125f * static_cast<float>(i % 32);
    std::vector<uint8_t> y1Host(GetShapeSize(yShape), 0), y2Host(GetShapeSize(yShape), 0);
    std::vector<uint8_t> s1Host(GetShapeSize(s1Shape), 0), s2Host(GetShapeSize(s2Shape), 0);

    void *xd = nullptr, *y1d = nullptr, *s1d = nullptr, *y2d = nullptr, *s2d = nullptr;
    aclTensor *x = nullptr, *y1 = nullptr, *s1 = nullptr, *y2 = nullptr, *s2 = nullptr;
    CHECK_RET(CreateAclTensor(xHost, xShape, &xd, aclDataType::ACL_FLOAT, &x) == 0, return -1);
    CHECK_RET(CreateAclTensor(y1Host, yShape, &y1d, aclDataType::ACL_FLOAT8_E4M3FN, &y1) == 0, return -1);
    CHECK_RET(CreateAclTensor(s1Host, s1Shape, &s1d, aclDataType::ACL_FLOAT8_E8M0, &s1) == 0, return -1);
    CHECK_RET(CreateAclTensor(y2Host, yShape, &y2d, aclDataType::ACL_FLOAT8_E4M3FN, &y2) == 0, return -1);
    CHECK_RET(CreateAclTensor(s2Host, s2Shape, &s2d, aclDataType::ACL_FLOAT8_E8M0, &s2) == 0, return -1);

    char* roundModeOptional = const_cast<char*>("rint");
    int64_t dstType = 36; // FLOAT8_E4M3FN
    int64_t scaleAlg = 0; // OCP
    double dstTypeMax = 0.0;

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnDynamicMxQuantWithDualAxisV2GetWorkspaceSize(x, roundModeOptional, dstType, scaleAlg, dstTypeMax,
                                                                 y1, s1, y2, s2, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "GetWorkspaceSize failed: " << ret << "\n"; return ret);
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, return -1);
    }
    ret = aclnnDynamicMxQuantWithDualAxisV2(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, return -1);

    std::vector<uint8_t> y1Out(GetShapeSize(yShape)), s1Out(GetShapeSize(s1Shape));
    aclrtMemcpy(y1Out.data(), y1Out.size(), y1d, y1Out.size(), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(s1Out.data(), s1Out.size(), s1d, s1Out.size(), ACL_MEMCPY_DEVICE_TO_HOST);
    std::cout << "fp32 input -> FP8 E4M3 (alg0) OK. sample y1[0..3]: ";
    for (int i = 0; i < 4; i++)
        std::cout << (int)y1Out[i] << " ";
    std::cout << "\n";

    aclrtFree(workspace);
    aclDestroyTensor(x);
    aclDestroyTensor(y1);
    aclDestroyTensor(s1);
    aclDestroyTensor(y2);
    aclDestroyTensor(s2);
    aclrtFree(xd);
    aclrtFree(y1d);
    aclrtFree(s1d);
    aclrtFree(y2d);
    aclrtFree(s2d);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
