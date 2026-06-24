/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include "op_runner.h"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "aclnn_fused_linear_silu.h"
#include "common.h"

namespace {

constexpr int64_t M = 2;
constexpr int64_t K = 256;
constexpr int64_t N = 4096;
constexpr size_t BF16_BYTES = 2;

void CheckAcl(aclError ret, const char *msg)
{
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error(std::string(msg) + ", ret=" + std::to_string(ret));
    }
}

void CheckAclnn(aclnnStatus ret, const char *msg)
{
    if (ret != ACL_SUCCESS) {
        throw std::runtime_error(std::string(msg) + ", ret=" + std::to_string(ret));
    }
}

aclTensor *CreateTensor(void *devPtr, const std::array<int64_t, 2> &shape)
{
    std::array<int64_t, 2> stride = {shape[1], 1};
    return aclCreateTensor(shape.data(), shape.size(), ACL_BF16, stride.data(), 0, ACL_FORMAT_ND,
        shape.data(), shape.size(), devPtr);
}

aclTensor *CreateVectorTensor(void *devPtr, int64_t length)
{
    std::array<int64_t, 1> shape = {length};
    std::array<int64_t, 1> stride = {1};
    return aclCreateTensor(shape.data(), shape.size(), ACL_BF16, stride.data(), 0, ACL_FORMAT_ND,
        shape.data(), shape.size(), devPtr);
}

} // namespace

int RunFusedLinearSiluExample()
{
    std::vector<uint8_t> xHost = ReadBinaryFile("../input/x.bin");
    std::vector<uint8_t> wHost = ReadBinaryFile("../input/weight.bin");
    std::vector<uint8_t> bHost = ReadBinaryFile("../input/bias.bin");
    std::vector<uint8_t> yHost(static_cast<size_t>(M * N * BF16_BYTES), 0);

    CheckAcl(aclInit(nullptr), "aclInit failed");
    CheckAcl(aclrtSetDevice(0), "aclrtSetDevice failed");
    aclrtStream stream = nullptr;
    CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream failed");

    void *xDev = nullptr;
    void *wDev = nullptr;
    void *bDev = nullptr;
    void *yDev = nullptr;
    CheckAcl(aclrtMalloc(&xDev, xHost.size(), ACL_MEM_MALLOC_HUGE_FIRST), "malloc x failed");
    CheckAcl(aclrtMalloc(&wDev, wHost.size(), ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight failed");
    CheckAcl(aclrtMalloc(&bDev, bHost.size(), ACL_MEM_MALLOC_HUGE_FIRST), "malloc bias failed");
    CheckAcl(aclrtMalloc(&yDev, yHost.size(), ACL_MEM_MALLOC_HUGE_FIRST), "malloc y failed");
    CheckAcl(aclrtMemcpy(xDev, xHost.size(), xHost.data(), xHost.size(), ACL_MEMCPY_HOST_TO_DEVICE), "copy x failed");
    CheckAcl(aclrtMemcpy(wDev, wHost.size(), wHost.data(), wHost.size(), ACL_MEMCPY_HOST_TO_DEVICE), "copy weight failed");
    CheckAcl(aclrtMemcpy(bDev, bHost.size(), bHost.data(), bHost.size(), ACL_MEMCPY_HOST_TO_DEVICE), "copy bias failed");

    aclTensor *x = CreateTensor(xDev, {M, K});
    aclTensor *weight = CreateTensor(wDev, {N, K});
    aclTensor *bias = CreateVectorTensor(bDev, N);
    aclTensor *y = CreateTensor(yDev, {M, N});

    uint64_t workspaceSize = 0;
    aclOpExecutor *executor = nullptr;
    CheckAclnn(aclnnFusedLinearSiluGetWorkspaceSize(x, weight, bias, y, &workspaceSize, &executor),
        "aclnnFusedLinearSiluGetWorkspaceSize failed");

    void *workspace = nullptr;
    if (workspaceSize > 0) {
        CheckAcl(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc workspace failed");
    }
    CheckAclnn(aclnnFusedLinearSilu(workspace, workspaceSize, executor, stream), "aclnnFusedLinearSilu failed");
    CheckAcl(aclrtSynchronizeStream(stream), "sync failed");
    CheckAcl(aclrtMemcpy(yHost.data(), yHost.size(), yDev, yHost.size(), ACL_MEMCPY_DEVICE_TO_HOST), "copy y failed");
    WriteBinaryFile("output_y.bin", yHost.data(), yHost.size());
    INFO_LOG("execute fused_linear_silu success");

    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclDestroyTensor(x);
    aclDestroyTensor(weight);
    aclDestroyTensor(bias);
    aclDestroyTensor(y);
    aclrtFree(xDev);
    aclrtFree(wDev);
    aclrtFree(bDev);
    aclrtFree(yDev);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
