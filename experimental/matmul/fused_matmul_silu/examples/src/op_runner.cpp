/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "op_runner.h"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "aclnn_fused_matmul_silu.h"
#include "fused_matmul_silu_example_common.h"

namespace {

constexpr int64_t M = 2;
constexpr int64_t K = 256;
constexpr int64_t N = 4096;
constexpr size_t BF16_BYTES = 2;
#ifdef ACLNN_SUCCESS
constexpr aclnnStatus kAclnnSuccess = ACLNN_SUCCESS;
#else
constexpr aclnnStatus kAclnnSuccess = static_cast<aclnnStatus>(ACL_SUCCESS);
#endif

void CheckAcl(aclError ret, const char* msg)
{
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error(std::string(msg) + ", ret=" + std::to_string(ret));
    }
}

void CheckAclnn(aclnnStatus ret, const char* msg)
{
    if (ret != kAclnnSuccess) {
        throw std::runtime_error(std::string(msg) + ", ret=" + std::to_string(ret));
    }
}

aclTensor* CreateTensor(void* devPtr, const std::array<int64_t, 2>& shape)
{
    std::array<int64_t, 2> stride = {shape[1], 1};
    return aclCreateTensor(shape.data(), shape.size(), ACL_BF16, stride.data(), 0, ACL_FORMAT_ND, shape.data(),
                           shape.size(), devPtr);
}

aclTensor* CreateVectorTensor(void* devPtr, int64_t length)
{
    std::array<int64_t, 1> shape = {length};
    std::array<int64_t, 1> stride = {1};
    return aclCreateTensor(shape.data(), shape.size(), ACL_BF16, stride.data(), 0, ACL_FORMAT_ND, shape.data(),
                           shape.size(), devPtr);
}

void FreeDevice(void*& ptr)
{
    if (ptr != nullptr) {
        aclrtFree(ptr);
        ptr = nullptr;
    }
}

void DestroyTensor(aclTensor*& tensor)
{
    if (tensor != nullptr) {
        aclDestroyTensor(tensor);
        tensor = nullptr;
    }
}

} // namespace

int RunFusedMatmulSiluExample()
{
    constexpr size_t xBytes = static_cast<size_t>(M * K * BF16_BYTES);
    constexpr size_t wBytes = static_cast<size_t>(N * K * BF16_BYTES);
    constexpr size_t bBytes = static_cast<size_t>(N * BF16_BYTES);
    constexpr size_t yBytes = static_cast<size_t>(M * N * BF16_BYTES);
    std::vector<uint8_t> xHost = ReadBinaryFile("../input/x.bin", xBytes);
    std::vector<uint8_t> wHost = ReadBinaryFile("../input/weight.bin", wBytes);
    std::vector<uint8_t> bHost = ReadBinaryFile("../input/bias.bin", bBytes);
    std::vector<uint8_t> yHost(yBytes, 0);

    aclrtStream stream = nullptr;
    void* xDev = nullptr;
    void* wDev = nullptr;
    void* bDev = nullptr;
    void* yDev = nullptr;
    void* workspace = nullptr;
    aclTensor* x = nullptr;
    aclTensor* weight = nullptr;
    aclTensor* bias = nullptr;
    aclTensor* y = nullptr;
    bool deviceSet = false;
    bool aclInitialized = false;

    auto cleanup = [&]() {
        FreeDevice(workspace);
        DestroyTensor(x);
        DestroyTensor(weight);
        DestroyTensor(bias);
        DestroyTensor(y);
        FreeDevice(xDev);
        FreeDevice(wDev);
        FreeDevice(bDev);
        FreeDevice(yDev);
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
            stream = nullptr;
        }
        if (deviceSet) {
            aclrtResetDevice(0);
            deviceSet = false;
        }
        if (aclInitialized) {
            aclFinalize();
            aclInitialized = false;
        }
    };

    try {
        CheckAcl(aclInit(nullptr), "aclInit failed");
        aclInitialized = true;
        CheckAcl(aclrtSetDevice(0), "aclrtSetDevice failed");
        deviceSet = true;
        CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream failed");

        CheckAcl(aclrtMalloc(&xDev, xHost.size(), ACL_MEM_MALLOC_HUGE_FIRST), "malloc x failed");
        CheckAcl(aclrtMalloc(&wDev, wHost.size(), ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight failed");
        CheckAcl(aclrtMalloc(&bDev, bHost.size(), ACL_MEM_MALLOC_HUGE_FIRST), "malloc bias failed");
        CheckAcl(aclrtMalloc(&yDev, yHost.size(), ACL_MEM_MALLOC_HUGE_FIRST), "malloc y failed");
        CheckAcl(aclrtMemcpy(xDev, xHost.size(), xHost.data(), xHost.size(), ACL_MEMCPY_HOST_TO_DEVICE),
                 "copy x failed");
        CheckAcl(aclrtMemcpy(wDev, wHost.size(), wHost.data(), wHost.size(), ACL_MEMCPY_HOST_TO_DEVICE),
                 "copy weight failed");
        CheckAcl(aclrtMemcpy(bDev, bHost.size(), bHost.data(), bHost.size(), ACL_MEMCPY_HOST_TO_DEVICE),
                 "copy bias failed");

        x = CreateTensor(xDev, {M, K});
        weight = CreateTensor(wDev, {N, K});
        bias = CreateVectorTensor(bDev, N);
        y = CreateTensor(yDev, {M, N});

        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        CheckAclnn(aclnnFusedMatmulSiluGetWorkspaceSize(x, weight, bias, y, &workspaceSize, &executor),
                   "aclnnFusedMatmulSiluGetWorkspaceSize failed");

        if (workspaceSize > 0) {
            CheckAcl(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace failed");
        }
        CheckAclnn(aclnnFusedMatmulSilu(workspace, workspaceSize, executor, stream), "aclnnFusedMatmulSilu failed");
        CheckAcl(aclrtSynchronizeStream(stream), "sync failed");
        CheckAcl(aclrtMemcpy(yHost.data(), yHost.size(), yDev, yHost.size(), ACL_MEMCPY_DEVICE_TO_HOST),
                 "copy y failed");
        WriteBinaryFile("output_y.bin", yHost.data(), yHost.size());
        INFO_LOG("execute fused_matmul_silu success");
        cleanup();
        return 0;
    } catch (...) {
        cleanup();
        throw;
    }
}
