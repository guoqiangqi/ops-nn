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
#include "acl/acl.h"
#include "aclnnop/aclnn_max_pool2d_with_mask.h"

#define CHECK_RET(cond, msg)     \
    do {                         \
        if (!(cond)) {           \
            printf("%s\n", msg); \
            return 1;            \
        }                        \
    } while (0)

static int64_t ShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (int64_t s : shape) {
        size *= s;
    }
    return size;
}

template <typename T>
static int CreateTensor(const std::vector<T>& data, const std::vector<int64_t>& shape, aclDataType dtype,
                        void** deviceAddr, aclTensor** tensor)
{
    int64_t size = ShapeSize(shape);
    CHECK_RET(aclrtMalloc(deviceAddr, size * sizeof(T), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
              "aclrtMalloc failed");
    CHECK_RET(aclrtMemcpy(*deviceAddr, size * sizeof(T), data.data(), size * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE) ==
                  ACL_SUCCESS,
              "aclrtMemcpy failed");
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    CHECK_RET(*tensor != nullptr, "aclCreateTensor failed");
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, "aclInit failed");
    CHECK_RET(aclrtSetDevice(deviceId) == ACL_SUCCESS, "aclrtSetDevice failed");
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, "aclrtCreateStream failed");

    std::vector<int64_t> xShape = {1, 1, 4, 4};
    std::vector<int64_t> outShape = {1, 1, 2, 2};
    int64_t maskW = ((2 * 2 + 15) / 16 + 1) * 32;
    std::vector<int64_t> indicesShape = {1, 1, 9, maskW};

    std::vector<float> xHost = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    std::vector<float> outHost(4, 0.0f);
    std::vector<int8_t> indicesHost(9 * maskW, 0);

    void* xDev = nullptr;
    void* outDev = nullptr;
    void* indicesDev = nullptr;
    aclTensor* x = nullptr;
    aclTensor* out = nullptr;
    aclTensor* indices = nullptr;
    CHECK_RET(CreateTensor(xHost, xShape, ACL_FLOAT, &xDev, &x) == 0, "create x failed");
    CHECK_RET(CreateTensor(outHost, outShape, ACL_FLOAT, &outDev, &out) == 0, "create out failed");
    CHECK_RET(CreateTensor(indicesHost, indicesShape, ACL_INT8, &indicesDev, &indices) == 0, "create indices failed");

    std::vector<int64_t> kernelSize = {3, 3};
    std::vector<int64_t> stride = {1, 1};
    std::vector<int64_t> padding = {0, 0};
    std::vector<int64_t> dilation = {1, 1};
    aclIntArray* kernelSizeArr = aclCreateIntArray(kernelSize.data(), kernelSize.size());
    aclIntArray* strideArr = aclCreateIntArray(stride.data(), stride.size());
    aclIntArray* paddingArr = aclCreateIntArray(padding.data(), padding.size());
    aclIntArray* dilationArr = aclCreateIntArray(dilation.data(), dilation.size());

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnMaxPool2dWithMaskGetWorkspaceSize(x, kernelSizeArr, strideArr, paddingArr, dilationArr, false, out,
                                                      indices, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, "aclnnMaxPool2dWithMaskGetWorkspaceSize failed");

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS,
                  "workspace malloc failed");
    }
    ret = aclnnMaxPool2dWithMask(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, "aclnnMaxPool2dWithMask failed");
    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, "sync failed");

    std::vector<float> outResult(4, 0.0f);
    std::vector<int8_t> indicesResult(9 * maskW, 0);
    aclrtMemcpy(outResult.data(), 4 * sizeof(float), outDev, 4 * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(indicesResult.data(), 9 * maskW, indicesDev, 9 * maskW, ACL_MEMCPY_DEVICE_TO_HOST);

    const float expectOut[4] = {11, 12, 15, 16};
    const int32_t expectIdx[4] = {10, 11, 14, 15};
    bool ok = true;
    for (int i = 0; i < 4; ++i) {
        if (outResult[i] != expectOut[i]) {
            printf("out[%d] = %f, expect %f\n", i, outResult[i], expectOut[i]);
            ok = false;
        }
    }
    for (int i = 0; i < 4; ++i) {
        int32_t got = 0;
        for (int b = 0; b < 4; ++b) {
            got |= static_cast<int32_t>(static_cast<uint8_t>(indicesResult[i * 4 + b])) << (8 * b);
        }
        if (got != expectIdx[i]) {
            printf("indices[%d] = %d, expect %d\n", i, got, expectIdx[i]);
            ok = false;
        }
    }
    printf("max_pool2d_with_mask example %s\n", ok ? "PASSED" : "FAILED");

    aclDestroyTensor(x);
    aclDestroyTensor(out);
    aclDestroyTensor(indices);
    aclDestroyIntArray(kernelSizeArr);
    aclDestroyIntArray(strideArr);
    aclDestroyIntArray(paddingArr);
    aclDestroyIntArray(dilationArr);
    aclrtFree(xDev);
    aclrtFree(outDev);
    aclrtFree(indicesDev);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return ok ? 0 : 1;
}
