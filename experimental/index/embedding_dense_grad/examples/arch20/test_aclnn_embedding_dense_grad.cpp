/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_embedding_dense_grad.cpp
 * \brief aclnnEmbeddingDenseGrad 两段式调用示例（ascend310p）
 */
#include <iostream>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_embedding_dense_grad.h"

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

static int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto i : shape) {
        size *= i;
    }
    return size;
}

static int Init(int32_t deviceId, aclrtStream* stream)
{
    auto ret = aclInit(nullptr);
    if (!(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclInit failed. ERROR: %d\n", ret);
        return ret;
    }
    ret = aclrtSetDevice(deviceId);
    if (!(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret);
        return ret;
    }
    ret = aclrtCreateStream(stream);
    if (!(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
        return ret;
    }
    return 0;
}

template <typename T>
static int CreateAclTensor(
    const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr, aclDataType dataType,
    aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    if (!(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret);
        return ret;
    }
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    if (!(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret);
        return ret;
    }
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(
        shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(),
        *deviceAddr);
    return 0;
}

static void DestroyTensor(aclTensor* tensor, void* deviceAddr)
{
    if (tensor != nullptr) {
        aclDestroyTensor(tensor);
    }
    if (deviceAddr != nullptr) {
        aclrtFree(deviceAddr);
    }
}

static std::vector<float> MakeGrad(int64_t rows, int64_t embeddingDim, float base)
{
    std::vector<float> grad(rows * embeddingDim, 0.0f);
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < embeddingDim; ++j) {
            grad[i * embeddingDim + j] = base + static_cast<float>(i) + static_cast<float>(j) * 0.01f;
        }
    }
    return grad;
}

// 两段式执行：取 workspace、分配/运行/同步、释放 workspace（从 RunEmbeddingDenseGradCase 抽出降复杂度）。
static int ExecEmbeddingDenseGrad(
    aclTensor* grad, aclTensor* idx, aclTensor* y, int64_t numWeights, int64_t paddingIdx, bool scaleGradByFreq,
    aclrtStream stream)
{
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnEmbeddingDenseGradGetWorkspaceSize(
        grad, idx, numWeights, paddingIdx, scaleGradByFreq, y, &workspaceSize, &executor);
    if (!(ret == ACL_SUCCESS)) {
        LOG_PRINT("GetWorkspaceSize failed. ERROR: %d\n", ret);
        return ret;
    }
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (!(ret == ACL_SUCCESS)) {
            LOG_PRINT("workspace malloc failed. ERROR: %d\n", ret);
            return ret;
        }
    }
    ret = aclnnEmbeddingDenseGrad(workspace, workspaceSize, executor, stream);
    if (!(ret == ACL_SUCCESS)) {
        LOG_PRINT("aclnnEmbeddingDenseGrad failed. ERROR: %d\n", ret);
        return ret;
    }
    ret = aclrtSynchronizeStream(stream);
    if (!(ret == ACL_SUCCESS)) {
        LOG_PRINT("sync failed. ERROR: %d\n", ret);
        return ret;
    }
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    return 0;
}

static int RunEmbeddingDenseGradCase(
    const std::string& name, int64_t numWeights, int64_t embeddingDim, const std::vector<int32_t>& idxHost,
    const std::vector<float>& gradHost, int64_t paddingIdx, bool scaleGradByFreq, aclrtStream stream)
{
    const int64_t rows = static_cast<int64_t>(idxHost.size());
    std::vector<int64_t> gradShape = {rows, embeddingDim};
    std::vector<int64_t> idxShape = {rows};
    std::vector<int64_t> yShape = {numWeights, embeddingDim};

    CHECK_RET(static_cast<int64_t>(gradHost.size()) == rows * embeddingDim,
              LOG_PRINT("bad gradHost size in %s\n", name.c_str());
              return 1);
    std::vector<float> yHost(numWeights * embeddingDim, 0.0f);

    void *gradDev = nullptr, *idxDev = nullptr, *yDev = nullptr;
    aclTensor *grad = nullptr, *idx = nullptr, *y = nullptr;
    auto ret = CreateAclTensor(gradHost, gradShape, &gradDev, ACL_FLOAT, &grad);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(idxHost, idxShape, &idxDev, ACL_INT32, &idx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(yHost, yShape, &yDev, ACL_FLOAT, &y);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = ExecEmbeddingDenseGrad(grad, idx, y, numWeights, paddingIdx, scaleGradByFreq, stream);
    if (!(ret == ACL_SUCCESS)) {
        return ret;
    }

    std::vector<float> out(numWeights * embeddingDim, 0.0f);
    ret = aclrtMemcpy(
        out.data(), out.size() * sizeof(float), yDev, out.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    if (!(ret == ACL_SUCCESS)) {
        LOG_PRINT("copy out failed. ERROR: %d\n", ret);
        return ret;
    }
    LOG_PRINT("[%s]\n", name.c_str());
    for (int64_t i = 0; i < numWeights; ++i) {
        LOG_PRINT("row %ld: %f\n", i, out[i * embeddingDim]);
    }

    DestroyTensor(grad, gradDev);
    DestroyTensor(idx, idxDev);
    DestroyTensor(y, yDev);
    return 0;
}

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    if (!(ret == ACL_SUCCESS)) {
        LOG_PRINT("Init acl failed. ERROR: %d\n", ret);
        return ret;
    }

    ret =
        RunEmbeddingDenseGradCase("base_d8_pad_minus1", 6, 8, {0, 1, 1, 3, 5}, MakeGrad(5, 8, 1.0f), -1, false, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret =
        RunEmbeddingDenseGradCase("padding_idx_1_d8", 6, 8, {0, 1, 1, 2, 4, 5}, MakeGrad(6, 8, 2.0f), 1, false, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = RunEmbeddingDenseGradCase(
        "scale_grad_by_freq_d8", 6, 8, {0, 1, 1, 1, 3, 5}, MakeGrad(6, 8, 3.0f), -1, true, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = RunEmbeddingDenseGradCase("non_aligned_d10", 6, 10, {0, 2, 2, 5}, MakeGrad(4, 10, 4.0f), -1, false, stream);
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
