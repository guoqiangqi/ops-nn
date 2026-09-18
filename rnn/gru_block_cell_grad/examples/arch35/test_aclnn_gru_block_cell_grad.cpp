/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "acl/acl.h"
#include "aclnn_gru_block_cell_grad.h"

namespace {

int32_t CheckAcl(aclError ret, int32_t line)
{
    if (ret != ACL_SUCCESS) {
        fprintf(stderr, "ACL error %d at line %d\n", (int32_t)ret, line);
        return 1;
    }
    return 0;
}

int32_t CheckAclnn(aclnnStatus ret, int32_t line)
{
    if (ret != 0) {
        fprintf(stderr, "ACLNN error %d at line %d\n", ret, line);
        return 1;
    }
    return 0;
}

#define CHECK_ACL(call)                        \
    do {                                       \
        if (CheckAcl((call), __LINE__) != 0) { \
            return 1;                          \
        }                                      \
    } while (0)

#define CHECK_ACLNN(call)                        \
    do {                                         \
        if (CheckAclnn((call), __LINE__) != 0) { \
            return 1;                            \
        }                                        \
    } while (0)

// 连续布局的fp32 ND张量：行主序strides，storage shape与view shape一致
struct DeviceTensor {
    void* devMem = nullptr;
    aclTensor* tensor = nullptr;

    ~DeviceTensor()
    {
        if (tensor != nullptr) {
            (void)aclDestroyTensor(tensor);
        }
        if (devMem != nullptr) {
            (void)aclrtFree(devMem);
        }
    }
};

int32_t CreateDeviceTensor(const std::vector<int64_t>& dims, const std::vector<float>& hostData, DeviceTensor& out)
{
    size_t elements = 1;
    for (int64_t dim : dims) {
        elements *= (size_t)dim;
    }
    const size_t bytes = elements * sizeof(float);
    if (CheckAcl(aclrtMalloc(&out.devMem, bytes, ACL_MEM_MALLOC_HUGE_FIRST), __LINE__) != 0) {
        return 1;
    }
    if (!hostData.empty()) {
        if (CheckAcl(aclrtMemcpy(out.devMem, bytes, hostData.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), __LINE__) !=
            0) {
            return 1;
        }
    }
    std::vector<int64_t> strides(dims.size(), 1);
    for (size_t i = dims.size(); i > 1; --i) {
        strides[i - 2] = strides[i - 1] * dims[i - 1];
    }
    out.tensor = aclCreateTensor(dims.data(), (uint64_t)dims.size(), ACL_FLOAT, strides.data(), 0, ACL_FORMAT_ND,
                                 dims.data(), (uint64_t)dims.size(), out.devMem);
    return (out.tensor == nullptr) ? 1 : 0;
}

} // namespace

int32_t main(int argc, char** argv)
{
    const int32_t deviceId = argc > 1 ? std::atoi(argv[1]) : 0;
    // 1. 初始化运行时并选择设备
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(deviceId));

    int32_t exitCode = 0;
    {
        // 2. 构造输入：batch=2、input_size=3、cell_size=4
        const int64_t batch = 2;
        const int64_t inputSize = 3;
        const int64_t cellSize = 4;
        const int64_t kDim = inputSize + cellSize;

        const std::vector<float> xHost((size_t)(batch * inputSize), 0.5f);
        const std::vector<float> hPrevHost((size_t)(batch * cellSize), 0.2f);
        const std::vector<float> wRuHost((size_t)(kDim * 2 * cellSize), 0.05f);
        const std::vector<float> wCHost((size_t)(kDim * cellSize), 0.05f);
        const std::vector<float> bRuHost((size_t)(2 * cellSize), 0.0f);
        const std::vector<float> bCHost((size_t)cellSize, 0.0f);
        const std::vector<float> rHost((size_t)(batch * cellSize), 0.5f);
        const std::vector<float> uHost((size_t)(batch * cellSize), 0.5f);
        const std::vector<float> cHost((size_t)(batch * cellSize), 0.1f);
        const std::vector<float> dHHost((size_t)(batch * cellSize), 1.0f);

        DeviceTensor x, hPrev, wRu, wC, bRu, bC, r, u, c, dH;
        DeviceTensor dX, dHPrev, dCBar, dRBarUBar;
        const std::vector<float> noInit;
        if (CreateDeviceTensor({batch, inputSize}, xHost, x) != 0 ||
            CreateDeviceTensor({batch, cellSize}, hPrevHost, hPrev) != 0 ||
            CreateDeviceTensor({kDim, 2 * cellSize}, wRuHost, wRu) != 0 ||
            CreateDeviceTensor({kDim, cellSize}, wCHost, wC) != 0 ||
            CreateDeviceTensor({2 * cellSize}, bRuHost, bRu) != 0 || CreateDeviceTensor({cellSize}, bCHost, bC) != 0 ||
            CreateDeviceTensor({batch, cellSize}, rHost, r) != 0 ||
            CreateDeviceTensor({batch, cellSize}, uHost, u) != 0 ||
            CreateDeviceTensor({batch, cellSize}, cHost, c) != 0 ||
            CreateDeviceTensor({batch, cellSize}, dHHost, dH) != 0 ||
            CreateDeviceTensor({batch, inputSize}, noInit, dX) != 0 ||
            CreateDeviceTensor({batch, cellSize}, noInit, dHPrev) != 0 ||
            CreateDeviceTensor({batch, cellSize}, noInit, dCBar) != 0 ||
            CreateDeviceTensor({batch, 2 * cellSize}, noInit, dRBarUBar) != 0) {
            exitCode = 1;
        }

        if (exitCode == 0) {
            // 3. 创建Stream并申请workspace
            aclrtStream stream = nullptr;
            CHECK_ACL(aclrtCreateStream(&stream));

            uint64_t workspaceSize = 0;
            aclOpExecutor* executor = nullptr;
            CHECK_ACLNN(aclnnGRUBlockCellGradGetWorkspaceSize(
                x.tensor, hPrev.tensor, wRu.tensor, wC.tensor, bRu.tensor, bC.tensor, r.tensor, u.tensor, c.tensor,
                dH.tensor, dX.tensor, dHPrev.tensor, dCBar.tensor, dRBarUBar.tensor, &workspaceSize, &executor));

            void* workspace = nullptr;
            if (workspaceSize > 0) {
                CHECK_ACL(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
            }

            // 4. 执行计算并同步
            CHECK_ACLNN(aclnnGRUBlockCellGrad(workspace, workspaceSize, executor, stream));
            CHECK_ACL(aclrtSynchronizeStream(stream));

            // 5. 回传结果
            std::vector<float> dXHost((size_t)(batch * inputSize), 0.0f);
            CHECK_ACL(aclrtMemcpy(dXHost.data(), dXHost.size() * sizeof(float), dX.devMem,
                                  dXHost.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST));
            printf("d_x[0] = %f\n", dXHost[0]);

            // 6. 释放workspace与Stream
            if (workspace != nullptr) {
                CHECK_ACL(aclrtFree(workspace));
            }
            CHECK_ACL(aclrtDestroyStream(stream));
        }
    }

    // 7. 释放设备与运行时资源
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());
    return exitCode;
}
