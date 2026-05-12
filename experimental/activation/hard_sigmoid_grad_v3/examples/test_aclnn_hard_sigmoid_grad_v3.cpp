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
#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_hardsigmoid_backward.h"

#define CHECK_RET(cond, expr) \
    do { \
        if (!(cond)) { \
            expr; \
        } \
    } while (0)

namespace {

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t size = 1;
    for (int64_t dim : shape) {
        size *= dim;
    }
    return size;
}

std::vector<int64_t> MakeStrides(const std::vector<int64_t> &shape)
{
    if (shape.empty()) {
        return {};
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = shape[static_cast<size_t>(i + 1)] * strides[static_cast<size_t>(i + 1)];
    }
    return strides;
}

aclError CreateAclTensor(
    const std::vector<int64_t> &shape, aclDataType dtype, void *device_addr, aclTensor **tensor)
{
    std::vector<int64_t> strides = MakeStrides(shape);
    const int64_t *shape_ptr = shape.empty() ? nullptr : shape.data();
    const int64_t *strides_ptr = strides.empty() ? nullptr : strides.data();
    *tensor = aclCreateTensor(
        shape_ptr, shape.size(), dtype, strides_ptr, 0, ACL_FORMAT_ND, shape_ptr, shape.size(), device_addr);
    return *tensor == nullptr ? ACL_ERROR_FAILURE : ACL_SUCCESS;
}

}  // namespace

int main()
{
    constexpr int32_t kDeviceId = 0;
    aclrtStream stream = nullptr;
    void *grad_device = nullptr;
    void *self_device = nullptr;
    void *out_device = nullptr;
    void *workspace = nullptr;
    aclTensor *grad_tensor = nullptr;
    aclTensor *self_tensor = nullptr;
    aclTensor *out_tensor = nullptr;
    aclOpExecutor *executor = nullptr;
    uint64_t workspace_size = 0;

    const std::vector<int64_t> shape = {4, 2};
    const std::vector<float> grad_host = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
    const std::vector<float> self_host = {-4.f, -2.f, -1.f, 0.f, 1.f, 2.f, 3.f, 4.f};
    std::vector<float> out_host(static_cast<size_t>(GetShapeSize(shape)), 0.f);
    const size_t bytes = out_host.size() * sizeof(float);

    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtSetDevice(kDeviceId);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclrtMalloc(&grad_device, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMalloc(&self_device, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMalloc(&out_device, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclrtMemcpy(grad_device, bytes, grad_host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemcpy(self_device, bytes, self_host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemset(out_device, bytes, 0, bytes);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = CreateAclTensor(shape, ACL_FLOAT, grad_device, &grad_tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(shape, ACL_FLOAT, self_device, &self_tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(shape, ACL_FLOAT, out_device, &out_tensor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclnnHardsigmoidBackwardGetWorkspaceSize(
        grad_tensor, self_tensor, out_tensor, &workspace_size, &executor);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    if (workspace_size > 0) {
        ret = aclrtMalloc(&workspace, workspace_size, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }

    ret = aclnnHardsigmoidBackward(workspace, workspace_size, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemcpy(out_host.data(), bytes, out_device, bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    const std::vector<float> expected = {0.f, 2.f / 6.f, 3.f / 6.f, 4.f / 6.f, 5.f / 6.f, 1.f, 0.f, 0.f};
    for (size_t i = 0; i < expected.size(); ++i) {
        std::printf("out[%zu] = %.6f\n", i, out_host[i]);
        if (std::abs(out_host[i] - expected[i]) > 1e-5f) {
            std::fprintf(stderr, "mismatch at %zu: got %.6f expected %.6f\n", i, out_host[i], expected[i]);
            return 1;
        }
    }

    aclDestroyTensor(grad_tensor);
    aclDestroyTensor(self_tensor);
    aclDestroyTensor(out_tensor);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtFree(grad_device);
    aclrtFree(self_device);
    aclrtFree(out_device);
    aclrtDestroyStream(stream);
    aclrtResetDevice(kDeviceId);
    aclFinalize();
    std::printf("hard_sigmoid_grad_v3 example passed\n");
    return 0;
}
