/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_union_sparse_gen.h"

#define CHECK_RET(cond, expr) \
    do {                      \
        if (!(cond)) {        \
            expr;             \
        }                     \
    } while (0)

namespace {
int64_t ShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (const int64_t dim : shape) {
        size *= dim;
    }
    return size;
}

template <typename T>
int CreateTensor(const std::vector<T>& host, const std::vector<int64_t>& shape, void** device, aclTensor** tensor)
{
    const auto bytes = static_cast<size_t>(ShapeSize(shape)) * sizeof(T);
    auto ret = aclrtMalloc(device, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemcpy(*device, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = shape[static_cast<size_t>(i + 1)] * strides[static_cast<size_t>(i + 1)];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), sizeof(T) == 8 ? ACL_INT64 : ACL_INT32, strides.data(), 0,
                              ACL_FORMAT_ND, shape.data(), shape.size(), *device);
    return *tensor == nullptr ? ACL_ERROR_FAILURE : ACL_SUCCESS;
}

int Run(int64_t blockY)
{
    aclrtStream stream = nullptr;
    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, return 1);
    CHECK_RET(aclrtSetDevice(0) == ACL_SUCCESS, return 2);
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, return 3);

    const std::vector<int64_t> sparseShape = {1, 3, 2};
    const std::vector<int64_t> countShape = {1, 3};
    const std::vector<int64_t> lengthShape = {2};
    const std::vector<int64_t> seqShape = {1};
    const std::vector<int64_t> unionShape = {1, 1, 1};
    const std::vector<int64_t> unionCountShape = {1, 1};
    const std::vector<int64_t> maskShape = {1, 1, blockY};
    const std::vector<int32_t> sparseHost = {0, -1, 0, 1, 1, -1};
    const std::vector<int32_t> countHost = {1, 2, 1};
    const std::vector<int64_t> qHost = {0, 3};
    const std::vector<int64_t> kvHost = {0, static_cast<int32_t>(blockY + 2)};
    const std::vector<int32_t> seqQHost = {2};
    const std::vector<int32_t> seqKvHost = {static_cast<int32_t>(blockY)};
    std::vector<int32_t> unionHost(ShapeSize(unionShape), 0);
    std::vector<int32_t> unionCountHost(ShapeSize(unionCountShape), 0);
    std::vector<int32_t> maskHost(ShapeSize(maskShape), 0);

    void* sparseDevice = nullptr;
    void* countDevice = nullptr;
    void* qDevice = nullptr;
    void* kvDevice = nullptr;
    void* seqQDevice = nullptr;
    void* seqKvDevice = nullptr;
    void* unionDevice = nullptr;
    void* unionCountDevice = nullptr;
    void* maskDevice = nullptr;
    aclTensor* sparse = nullptr;
    aclTensor* count = nullptr;
    aclTensor* qLengths = nullptr;
    aclTensor* kvLengths = nullptr;
    aclTensor* seqQ = nullptr;
    aclTensor* seqKv = nullptr;
    aclTensor* unionIdx = nullptr;
    aclTensor* unionCount = nullptr;
    aclTensor* exactMask = nullptr;
    CHECK_RET(CreateTensor(sparseHost, sparseShape, &sparseDevice, &sparse) == ACL_SUCCESS, return 4);
    CHECK_RET(CreateTensor(countHost, countShape, &countDevice, &count) == ACL_SUCCESS, return 4);
    CHECK_RET(CreateTensor(qHost, lengthShape, &qDevice, &qLengths) == ACL_SUCCESS, return 4);
    CHECK_RET(CreateTensor(kvHost, lengthShape, &kvDevice, &kvLengths) == ACL_SUCCESS, return 4);
    CHECK_RET(CreateTensor(seqQHost, seqShape, &seqQDevice, &seqQ) == ACL_SUCCESS, return 4);
    CHECK_RET(CreateTensor(seqKvHost, seqShape, &seqKvDevice, &seqKv) == ACL_SUCCESS, return 4);
    CHECK_RET(CreateTensor(unionHost, unionShape, &unionDevice, &unionIdx) == ACL_SUCCESS, return 4);
    CHECK_RET(CreateTensor(unionCountHost, unionCountShape, &unionCountDevice, &unionCount) == ACL_SUCCESS, return 4);
    CHECK_RET(CreateTensor(maskHost, maskShape, &maskDevice, &exactMask) == ACL_SUCCESS, return 4);

    const int64_t shapeData[] = {1, blockY};
    auto* blockShape = aclCreateIntArray(shapeData, 2);
    CHECK_RET(blockShape != nullptr, return 4);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnUnionSparseGenGetWorkspaceSize(sparse, count, qLengths, kvLengths, seqQ, seqKv, blockShape, 8,
                                                   int64_t{1}, -1, -1, 4, true, 0, 1, 1, unionIdx, unionCount,
                                                   exactMask, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, return 5);
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, return 6);
    }
    CHECK_RET(aclnnUnionSparseGen(workspace, workspaceSize, executor, stream) == ACL_SUCCESS, return 7);
    CHECK_RET(aclrtSynchronizeStream(stream) == ACL_SUCCESS, return 8);
    CHECK_RET(aclrtMemcpy(unionHost.data(), unionHost.size() * sizeof(int32_t), unionDevice,
                          unionHost.size() * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
              return 9);
    CHECK_RET(aclrtMemcpy(unionCountHost.data(), unionCountHost.size() * sizeof(int32_t), unionCountDevice,
                          unionCountHost.size() * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
              return 9);
    CHECK_RET(aclrtMemcpy(maskHost.data(), maskHost.size() * sizeof(int32_t), maskDevice,
                          maskHost.size() * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS,
              return 9);
    printf("observed union_count=%d union_prefix=[%d] mask_prefix=[%d]\n", unionCountHost[0], unionHost[0],
           maskHost[0]);

    bool ok = unionCountHost[0] == 1 && unionHost[0] == 0;
    for (int64_t i = 0; i < blockY - 1; ++i) {
        ok = ok && maskHost[static_cast<size_t>(i)] == 3;
    }
    ok = ok && maskHost[static_cast<size_t>(blockY - 1)] == 2;

    aclDestroyTensor(sparse);
    aclDestroyTensor(count);
    aclDestroyTensor(qLengths);
    aclDestroyTensor(kvLengths);
    aclDestroyTensor(seqQ);
    aclDestroyTensor(seqKv);
    aclDestroyTensor(unionIdx);
    aclDestroyTensor(unionCount);
    aclDestroyTensor(exactMask);
    aclrtFree(sparseDevice);
    aclrtFree(countDevice);
    aclrtFree(qDevice);
    aclrtFree(kvDevice);
    aclrtFree(seqQDevice);
    aclrtFree(seqKvDevice);
    aclrtFree(unionDevice);
    aclrtFree(unionCountDevice);
    aclrtFree(maskDevice);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclDestroyIntArray(blockShape);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    if (!ok) {
        printf("UnionSparseGen mismatch\n");
        return 10;
    }
    printf("UnionSparseGen OK: union_count=%d, union=[%d], mask_prefix=[%d]\n", unionCountHost[0], unionHost[0],
           maskHost[0]);
    return 0;
}
} // namespace

int main() { return Run(128); }
