/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file test_aclnn_grouped_matmul_situ_quant.cpp
 * \brief Installed-package ACLNN smoke test for the Ascend 950 MXFP8 x MXFP4 fused operator.
 */

#include <cstdint>
#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_grouped_matmul_situ_quant.h"

namespace {
constexpr int32_t DEVICE_ID = 0;
constexpr int64_t EXPERTS = 2;
constexpr int64_t M = 32;
constexpr int64_t K = 256;
constexpr int64_t N = 64;

void PrintRecentError(const char* stage, int status)
{
    const char* message = aclGetRecentErrMsg();
    std::printf("%s failed, status=%d; aclGetRecentErrMsg: %s\n", stage, status,
                message == nullptr ? "<no message; inspect the first plog error>" : message);
}

#define CHECK_ACL(expr)                                                                                              \
    do {                                                                                                             \
        const auto status = (expr);                                                                                  \
        if (status != ACL_SUCCESS) {                                                                                 \
            PrintRecentError(#expr, static_cast<int>(status));                                                       \
            return static_cast<int>(status);                                                                         \
        }                                                                                                            \
    } while (0)

int64_t ShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (const int64_t dim : shape) {
        size *= dim;
    }
    return size;
}

std::vector<int64_t> ContiguousStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = shape[static_cast<size_t>(i + 1)] * strides[static_cast<size_t>(i + 1)];
    }
    return strides;
}

struct TensorResource {
    void* device = nullptr;
    aclTensor* tensor = nullptr;
};

void DestroyTensor(TensorResource& resource)
{
    if (resource.tensor != nullptr) {
        aclDestroyTensor(resource.tensor);
        resource.tensor = nullptr;
    }
    if (resource.device != nullptr) {
        aclrtFree(resource.device);
        resource.device = nullptr;
    }
}

template <typename T>
int CreateTensor(const std::vector<T>& hostData, const std::vector<int64_t>& viewShape,
                 const std::vector<int64_t>& storageShape, aclDataType dtype, aclFormat format,
                 TensorResource& resource)
{
    const size_t bytes = hostData.size() * sizeof(T);
    CHECK_ACL(aclrtMalloc(&resource.device, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(resource.device, bytes, hostData.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    const std::vector<int64_t> strides = ContiguousStrides(viewShape);
    resource.tensor = aclCreateTensor(viewShape.data(), viewShape.size(), dtype, strides.data(), 0, format,
                                      storageShape.data(), storageShape.size(), resource.device);
    if (resource.tensor == nullptr) {
        std::printf("aclCreateTensor failed for rank %zu\n", viewShape.size());
        return 1;
    }
    return 0;
}

int RunExample()
{
    aclrtStream stream = nullptr;
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(DEVICE_ID));
    CHECK_ACL(aclrtCreateStream(&stream));

    // The view shape is the mathematical tensor shape used by ACLNN checks.
    // The weight storage shape is the exact A5 ZN layout consumed by
    // GroupedWeightPrologueMx: [E,K/32,N/16,16,32] in FP4 elements.
    const std::vector<int64_t> xShape = {M, K};
    const std::vector<int64_t> weightViewShape = {EXPERTS, K, N};
    const std::vector<int64_t> weightStorageShape = {EXPERTS, K / 32, N / 16, 16, 32};
    const std::vector<int64_t> scaleBShape = {EXPERTS, N, K / 64, 2};
    const std::vector<int64_t> scaleAShape = {M, K / 64, 2};
    const std::vector<int64_t> groupListShape = {EXPERTS};
    const std::vector<int64_t> yShape = {M, N / 2};
    const std::vector<int64_t> yScaleShape = {M, (N / 2 + 63) / 64, 2};

    // E4M3 code 0x38 is 1.0.  Packed E2M1 byte 0x11 contains two positive
    // low-magnitude FP4 values.  E8M0 code 127 represents unit scale.
    std::vector<uint8_t> xData(ShapeSize(xShape), 0x38);
    std::vector<uint8_t> weightData(EXPERTS * K * N / 2, 0x11);
    std::vector<uint8_t> scaleBData(ShapeSize(scaleBShape), 127);
    std::vector<uint8_t> scaleAData(ShapeSize(scaleAShape), 127);
    std::vector<int64_t> groupListData = {M / 2, M / 2};
    std::vector<uint8_t> yData(ShapeSize(yShape), 0);
    std::vector<uint8_t> yScaleData(ShapeSize(yScaleShape), 0);

    TensorResource x;
    TensorResource weight;
    TensorResource scaleB;
    TensorResource scaleA;
    TensorResource groupList;
    TensorResource y;
    TensorResource yScale;
    int ret = 0;
    ret |= CreateTensor(xData, xShape, xShape, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND, x);
    ret |= CreateTensor(weightData, weightViewShape, weightStorageShape, ACL_FLOAT4_E2M1,
                        ACL_FORMAT_FRACTAL_NZ, weight);
    ret |= CreateTensor(scaleBData, scaleBShape, scaleBShape, ACL_FLOAT8_E8M0, ACL_FORMAT_NCHW, scaleB);
    ret |= CreateTensor(scaleAData, scaleAShape, scaleAShape, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, scaleA);
    ret |= CreateTensor(groupListData, groupListShape, groupListShape, ACL_INT64, ACL_FORMAT_ND, groupList);
    ret |= CreateTensor(yData, yShape, yShape, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND, y);
    ret |= CreateTensor(yScaleData, yScaleShape, yScaleShape, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, yScale);
    if (ret != 0) {
        std::printf("input tensor construction failed\n");
    } else {
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        std::printf("ACLNN preflight: E=%lld M=%lld K=%lld N=%lld; beta=4 linearBeta=25 groupListType=1\n",
                    static_cast<long long>(EXPERTS), static_cast<long long>(M),
                    static_cast<long long>(K), static_cast<long long>(N));
        std::printf("dtype ids: x=%d weight=%d scaleA/B=%d groupList=%d; scaleA=[%lld,%lld,2] "
                    "yScale=[%lld,%lld,2]; scaleA/yScale format=ND\n",
                    static_cast<int>(ACL_FLOAT8_E4M3FN), static_cast<int>(ACL_FLOAT4_E2M1),
                    static_cast<int>(ACL_FLOAT8_E8M0), static_cast<int>(ACL_INT64),
                    static_cast<long long>(M), static_cast<long long>(K / 64),
                    static_cast<long long>(M), static_cast<long long>((N / 2 + 63) / 64));
        const aclnnStatus workspaceStatus = aclnnGroupedMatmulSituQuantGetWorkspaceSize(
            x.tensor, weight.tensor, scaleB.tensor, scaleA.tensor, groupList.tensor, 4.0, 25.0, true, 1,
            y.tensor, yScale.tensor, &workspaceSize, &executor);
        if (workspaceStatus != ACL_SUCCESS) {
            PrintRecentError("aclnnGroupedMatmulSituQuantGetWorkspaceSize", static_cast<int>(workspaceStatus));
            ret = static_cast<int>(workspaceStatus);
        } else {
            void* workspace = nullptr;
            if (workspaceSize > 0) {
                const aclError mallocStatus = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
                if (mallocStatus != ACL_SUCCESS) {
                    std::printf("workspace allocation failed, status=%d\n", static_cast<int>(mallocStatus));
                    ret = static_cast<int>(mallocStatus);
                }
            }
            if (ret == 0) {
                std::printf("[EXAMPLE] fused launch; awaiting stream synchronization\n");
                std::fflush(stdout);
                const aclnnStatus launchStatus =
                    aclnnGroupedMatmulSituQuant(workspace, workspaceSize, executor, stream);
                if (launchStatus != ACL_SUCCESS) {
                    PrintRecentError("aclnnGroupedMatmulSituQuant", static_cast<int>(launchStatus));
                    ret = static_cast<int>(launchStatus);
                } else {
                    const aclError syncStatus = aclrtSynchronizeStream(stream);
                    if (syncStatus != ACL_SUCCESS) {
                        PrintRecentError("aclrtSynchronizeStream", static_cast<int>(syncStatus));
                        ret = static_cast<int>(syncStatus);
                    } else {
                        std::printf("[EXAMPLE] fused stream synchronized successfully\n");
                    }
                }
            }
            if (workspace != nullptr) {
                aclrtFree(workspace);
            }
        }
    }

    if (ret == 0) {
        const aclError yCopyStatus =
            aclrtMemcpy(yData.data(), yData.size(), y.device, yData.size(), ACL_MEMCPY_DEVICE_TO_HOST);
        const aclError scaleCopyStatus = aclrtMemcpy(yScaleData.data(), yScaleData.size(), yScale.device,
                                                     yScaleData.size(), ACL_MEMCPY_DEVICE_TO_HOST);
        if (yCopyStatus != ACL_SUCCESS || scaleCopyStatus != ACL_SUCCESS) {
            std::printf("output copy failed, y status=%d, scale status=%d\n", static_cast<int>(yCopyStatus),
                        static_cast<int>(scaleCopyStatus));
            ret = (yCopyStatus != ACL_SUCCESS) ? static_cast<int>(yCopyStatus) : static_cast<int>(scaleCopyStatus);
        } else {
            std::printf("GroupedMatmulSituQuant example success: y[0]=0x%02x, yScale[0]=0x%02x\n",
                        static_cast<unsigned>(yData[0]), static_cast<unsigned>(yScaleData[0]));
        }
    }

    DestroyTensor(yScale);
    DestroyTensor(y);
    DestroyTensor(groupList);
    DestroyTensor(scaleA);
    DestroyTensor(scaleB);
    DestroyTensor(weight);
    DestroyTensor(x);
    aclrtDestroyStream(stream);
    aclrtResetDevice(DEVICE_ID);
    aclFinalize();
    return ret;
}
} // namespace

int main()
{
    return RunExample();
}
