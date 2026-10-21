/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_union_sparse_meta.h"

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

int CreateTensor(const std::vector<int32_t>& host, const std::vector<int64_t>& shape, void** device,
                 aclTensor** tensor)
{
    const auto bytes = static_cast<size_t>(ShapeSize(shape)) * sizeof(int32_t);
    auto ret = aclrtMalloc(device, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = aclrtMemcpy(*device, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = shape[static_cast<size_t>(i + 1)] * strides[static_cast<size_t>(i + 1)];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), ACL_INT32, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                              shape.size(), *device);
    return *tensor == nullptr ? ACL_ERROR_FAILURE : ACL_SUCCESS;
}

int Run()
{
    aclrtStream stream = nullptr;
    CHECK_RET(aclInit(nullptr) == ACL_SUCCESS, return 1);
    CHECK_RET(aclrtSetDevice(0) == ACL_SUCCESS, return 2);
    CHECK_RET(aclrtCreateStream(&stream) == ACL_SUCCESS, return 3);

    const std::vector<int64_t> sparseShape = {1, 3, 2};
    const std::vector<int64_t> countShape = {1, 3};
    const std::vector<int64_t> lengthShape = {2};
    const std::vector<int64_t> unionShape = {1, 1, 16};
    const std::vector<int64_t> unionCountShape = {1, 1};
    const std::vector<int64_t> maskShape = {1, 1, 128};
    const std::vector<int32_t> sparseHost = {0, -1, 0, 1, 1, -1};
    const std::vector<int32_t> countHost = {1, 2, 1};
    const std::vector<int32_t> qHost = {0, 3};
    const std::vector<int32_t> kvHost = {0, 10};
    std::vector<int32_t> unionHost(ShapeSize(unionShape), 0);
    std::vector<int32_t> unionCountHost(ShapeSize(unionCountShape), 0);
    std::vector<int32_t> maskHost(ShapeSize(maskShape), 0);

    void* sparseDevice = nullptr;
    void* countDevice = nullptr;
    void* qDevice = nullptr;
    void* kvDevice = nullptr;
    void* unionDevice = nullptr;
    void* unionCountDevice = nullptr;
    void* maskDevice = nullptr;
    aclTensor* sparse = nullptr;
    aclTensor* count = nullptr;
    aclTensor* qLengths = nullptr;
    aclTensor* kvLengths = nullptr;
    aclTensor* unionIdx = nullptr;
    aclTensor* unionCount = nullptr;
    aclTensor* exactMask = nullptr;
    CHECK_RET(CreateTensor(sparseHost, sparseShape, &sparseDevice, &sparse) == ACL_SUCCESS, return 4);
    CHECK_RET(CreateTensor(countHost, countShape, &countDevice, &count) == ACL_SUCCESS, return 4);
    CHECK_RET(CreateTensor(qHost, lengthShape, &qDevice, &qLengths) == ACL_SUCCESS, return 4);
    CHECK_RET(CreateTensor(kvHost, lengthShape, &kvDevice, &kvLengths) == ACL_SUCCESS, return 4);
    CHECK_RET(CreateTensor(unionHost, unionShape, &unionDevice, &unionIdx) == ACL_SUCCESS, return 4);
    CHECK_RET(CreateTensor(unionCountHost, unionCountShape, &unionCountDevice, &unionCount) == ACL_SUCCESS, return 4);
    CHECK_RET(CreateTensor(maskHost, maskShape, &maskDevice, &exactMask) == ACL_SUCCESS, return 4);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnUnionSparseMetaGetWorkspaceSize(
        sparse, count, qLengths, kvLengths, nullptr, nullptr, 1, 8, 8, true, 16, 1, 2, unionIdx, unionCount,
        exactMask, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, return 5);
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        CHECK_RET(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS, return 6);
    }
    CHECK_RET(aclnnUnionSparseMeta(workspace, workspaceSize, executor, stream) == ACL_SUCCESS, return 7);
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
    printf("observed union_count=%d union_prefix=[%d,%d,%d] mask_prefix=[%d,%d,%d]\n", unionCountHost[0],
           unionHost[0], unionHost[1], unionHost[2], maskHost[0], maskHost[8], maskHost[16]);

    bool ok = unionCountHost[0] == 2 && unionHost[0] == 0 && unionHost[1] == 1;
    for (int i = 2; i < 16; ++i) {
        ok = ok && unionHost[static_cast<size_t>(i)] == -1;
    }
    for (int i = 0; i < 8; ++i) {
        ok = ok && maskHost[static_cast<size_t>(i)] == 3;
    }
    ok = ok && maskHost[8] == 6 && maskHost[9] == 4;
    for (int i = 10; i < 128; ++i) {
        ok = ok && maskHost[static_cast<size_t>(i)] == 0;
    }

    aclDestroyTensor(sparse);
    aclDestroyTensor(count);
    aclDestroyTensor(qLengths);
    aclDestroyTensor(kvLengths);
    aclDestroyTensor(unionIdx);
    aclDestroyTensor(unionCount);
    aclDestroyTensor(exactMask);
    aclrtFree(sparseDevice);
    aclrtFree(countDevice);
    aclrtFree(qDevice);
    aclrtFree(kvDevice);
    aclrtFree(unionDevice);
    aclrtFree(unionCountDevice);
    aclrtFree(maskDevice);
    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    if (!ok) {
        printf("UnionSparseMeta mismatch\n");
        return 10;
    }
    printf("UnionSparseMeta OK: union_count=%d, union=[%d,%d], mask_prefix=[%d,%d,%d]\n", unionCountHost[0],
           unionHost[0], unionHost[1], maskHost[0], maskHost[8], maskHost[9]);
    return 0;
}
} // namespace

int main()
{
    return Run();
}
