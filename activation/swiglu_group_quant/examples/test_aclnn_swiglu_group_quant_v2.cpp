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
#include <memory>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_swiglu_group_quant_v2.h"

#define CHECK_RET(cond, action) \
    do {                        \
        if (!(cond)) {          \
            action;             \
        }                       \
    } while (0)

namespace {
int64_t Numel(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (int64_t dim : shape) {
        size *= dim;
    }
    return size;
}

template <typename T>
int CreateTensor(const std::vector<T>& host, const std::vector<int64_t>& shape, aclDataType dtype, void** device,
                 aclTensor** tensor)
{
    const size_t bytes = host.size() * sizeof(T);
    auto ret = aclrtMalloc(device, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemcpy(*device, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                              shape.size(), *device);
    return *tensor == nullptr ? ACL_ERROR_INVALID_PARAM : ACL_SUCCESS;
}
} // namespace

int main()
{
    constexpr int32_t deviceId = 0;
    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, return 1);
    CHECK_RET(aclrtSetDevice(deviceId) == ACL_SUCCESS, return 1);
    aclrtStream stream = nullptr;
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, return 1);

    const std::vector<int64_t> xShape{64, 128};
    const std::vector<int64_t> yShape{64, 64};
    const std::vector<int64_t> scaleShape{64, 1, 2};
    std::vector<uint16_t> xHost(Numel(xShape), 0x3C00); // FP16 1.0
    std::vector<uint8_t> yHost(Numel(yShape), 0);
    std::vector<uint8_t> scaleHost(Numel(scaleShape), 0);
    std::vector<uint16_t> originHost(Numel(yShape), 0);

    void *xAddr = nullptr, *yAddr = nullptr, *scaleAddr = nullptr, *originAddr = nullptr;
    aclTensor *x = nullptr, *y = nullptr, *scale = nullptr, *origin = nullptr;
    CHECK_RET(CreateTensor(xHost, xShape, ACL_FLOAT16, &xAddr, &x) == ACL_SUCCESS, return 1);
    CHECK_RET(CreateTensor(yHost, yShape, ACL_FLOAT8_E4M3FN, &yAddr, &y) == ACL_SUCCESS, return 1);
    CHECK_RET(CreateTensor(scaleHost, scaleShape, ACL_FLOAT8_E8M0, &scaleAddr, &scale) == ACL_SUCCESS, return 1);
    CHECK_RET(CreateTensor(originHost, yShape, ACL_FLOAT16, &originAddr, &origin) == ACL_SUCCESS, return 1);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnSwigluGroupQuantV2GetWorkspaceSize(x, nullptr, nullptr, nullptr, ACL_FLOAT8_E4M3FN, 5, 32, true,
                                                       7.0, 15.0, true, 1.702, 1.0, y, scale, origin, &workspaceSize,
                                                       &executor);
    CHECK_RET(ret == ACL_SUCCESS, return 1);
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, return 1);
    }
    ret = aclnnSwigluGroupQuantV2(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, return 1);
    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, return 1);

    if (workspace != nullptr)
        aclrtFree(workspace);
    aclDestroyTensor(x);
    aclDestroyTensor(y);
    aclDestroyTensor(scale);
    aclDestroyTensor(origin);
    aclrtFree(xAddr);
    aclrtFree(yAddr);
    aclrtFree(scaleAddr);
    aclrtFree(originAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    std::cout << "aclnnSwigluGroupQuantV2 example succeeded" << std::endl;
    return 0;
}
