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
 * @file test_aclnn_dynamic_gru_v2_hidden_v2.cpp
 * @brief aclnnDynamicGRUV2HiddenV2 调用样例（FP32，T=4/B=2/H=8，UNIDIRECTIONAL，zrh 门序，训练模式）。
 */

#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_dynamic_gru_v2_hidden_v2.h"

#define CHECK_RET(cond, expr) \
    do {                      \
        if (!(cond)) {        \
            expr;             \
        }                     \
    } while (0)

namespace {
constexpr int64_t T = 4;
constexpr int64_t B = 2;
constexpr int64_t H = 8;
constexpr int64_t H3 = 3 * H;

int64_t ShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto d : shape) {
        size *= d;
    }
    return size;
}

template <typename TData>
int CreateTensor(const std::vector<TData>& host, const std::vector<int64_t>& shape, void** deviceAddr,
                 aclDataType dtype, aclTensor** tensor)
{
    auto bytes = static_cast<size_t>(ShapeSize(shape)) * sizeof(TData);
    auto ret = aclrtMalloc(deviceAddr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemcpy(*deviceAddr, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                              shape.size(), *deviceAddr);
    return *tensor == nullptr ? ACL_ERROR_FAILURE : ACL_SUCCESS;
}

void PrintTensor(const char* name, const std::vector<int64_t>& shape, void* deviceAddr)
{
    std::vector<float> host(static_cast<size_t>(ShapeSize(shape)), 0.0f);
    aclrtMemcpy(host.data(), host.size() * sizeof(float), deviceAddr, host.size() * sizeof(float),
                ACL_MEMCPY_DEVICE_TO_HOST);
    std::cout << "=== " << name << " ===" << std::endl;
    for (size_t i = 0; i < host.size(); ++i) {
        std::cout << "  [" << i << "] = " << host[i] << std::endl;
    }
}
} // namespace

int main()
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtSetDevice(0);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> xwShape = {T, B, H3};
    std::vector<int64_t> wShape = {H, H3};
    std::vector<int64_t> biasShape = {H3};
    std::vector<int64_t> outShape = {T, B, H};

    std::vector<float> xwHost(static_cast<size_t>(ShapeSize(xwShape)), 0.5f);
    std::vector<float> wHost(static_cast<size_t>(ShapeSize(wShape)), 0.1f);
    std::vector<float> biasHost(static_cast<size_t>(ShapeSize(biasShape)), 0.2f);
    std::vector<float> outHost(static_cast<size_t>(ShapeSize(outShape)), 0.0f);

    void* xwDev = nullptr;
    void* wDev = nullptr;
    void* biasDev = nullptr;
    void* yDev = nullptr;
    void* ohDev = nullptr;
    void* updDev = nullptr;
    void* rstDev = nullptr;
    void* nwDev = nullptr;
    void* hnDev = nullptr;
    aclTensor* xw = nullptr;
    aclTensor* w = nullptr;
    aclTensor* bias = nullptr;
    aclTensor* y = nullptr;
    aclTensor* oh = nullptr;
    aclTensor* upd = nullptr;
    aclTensor* rst = nullptr;
    aclTensor* nw = nullptr;
    aclTensor* hn = nullptr;

    ret = CreateTensor(xwHost, xwShape, &xwDev, ACL_FLOAT, &xw);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateTensor(wHost, wShape, &wDev, ACL_FLOAT, &w);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateTensor(biasHost, biasShape, &biasDev, ACL_FLOAT, &bias);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateTensor(outHost, outShape, &yDev, ACL_FLOAT, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateTensor(outHost, outShape, &ohDev, ACL_FLOAT, &oh);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateTensor(outHost, outShape, &updDev, ACL_FLOAT, &upd);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateTensor(outHost, outShape, &rstDev, ACL_FLOAT, &rst);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateTensor(outHost, outShape, &nwDev, ACL_FLOAT, &nw);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateTensor(outHost, outShape, &hnDev, ACL_FLOAT, &hn);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnDynamicGRUV2HiddenV2GetWorkspaceSize(xw, w, bias, nullptr, nullptr, "UNIDIRECTIONAL", 1, 1.0, -1.0, 0,
                                                    true, "tanh", "zrh", true, true, y, oh, upd, rst, nw, hn,
                                                    &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "GetWorkspaceSize failed: " << ret << std::endl; return ret);

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
    }
    ret = aclnnDynamicGRUV2HiddenV2(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, std::cout << "aclnnDynamicGRUV2HiddenV2 failed: " << ret << std::endl; return ret);
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    PrintTensor("y", outShape, yDev);
    PrintTensor("hidden_new", outShape, hnDev);

    aclDestroyTensor(xw);
    aclDestroyTensor(w);
    aclDestroyTensor(bias);
    aclDestroyTensor(y);
    aclDestroyTensor(oh);
    aclDestroyTensor(upd);
    aclDestroyTensor(rst);
    aclDestroyTensor(nw);
    aclDestroyTensor(hn);
    aclrtFree(xwDev);
    aclrtFree(wDev);
    aclrtFree(biasDev);
    aclrtFree(yDev);
    aclrtFree(ohDev);
    aclrtFree(updDev);
    aclrtFree(rstDev);
    aclrtFree(nwDev);
    aclrtFree(hnDev);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
