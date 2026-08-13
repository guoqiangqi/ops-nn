/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * A16S4 INT4 end-to-end test: preprocess -> wqbmmNz
 */
#include <iostream>
#include <vector>
#include <cstring>
#include "acl/acl.h"
#include "aclnn_weight_quant_preprocess.h"
#include "aclnn_weight_quant_batch_matmul_nz.h"

int main()
{
    aclInit(nullptr);
    aclrtSetDevice(0);

    int64_t M = 16;
    int64_t K = 256;
    int64_t N = 128;
    aclDataType xDtype = ACL_FLOAT16;
    aclDataType weightDtype = ACL_INT4;
    aclDataType scaleDtype = ACL_FLOAT16;
    aclDataType xScaleDtype = ACL_DT_UNDEFINED;
    int64_t kGroupSize = 0; // per-channel
    int antiquantGroupSize = 0;

    std::cout << "=== A16S4 INT4 end-to-end: preprocess -> wqbmmv2 ===" << std::endl;
    std::cout << "M=" << M << ", K=" << K << ", N=" << N << std::endl;

    // ========== Step 1: preprocess ==========
    // weight: INT4, shape=(K, N), non-transposed stride=(N, 1)
    std::vector<int64_t> weightShape = {K, N};
    std::vector<int64_t> weightStride = {N, 1};
    std::vector<int64_t> weightStorageShape = {K, N};
    uint64_t weightSize = K * (N / 2);
    void* weightDevice = nullptr;
    aclrtMalloc(&weightDevice, weightSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(weightDevice, weightSize, 0, weightSize);

    aclTensor* weight = aclCreateTensor(weightShape.data(), weightShape.size(), ACL_INT4, weightStride.data(), 0,
                                        ACL_FORMAT_ND, weightStorageShape.data(), weightStorageShape.size(),
                                        weightDevice);

    // weightScale: FP16, shape=(N,)
    std::vector<int64_t> scaleShape = {N};
    std::vector<int64_t> scaleStride = {1};
    uint64_t scaleSize = N * 2;
    void* scaleDevice = nullptr;
    aclrtMalloc(&scaleDevice, scaleSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(scaleDevice, scaleSize, 0, scaleSize);

    aclTensor* weightScale = aclCreateTensor(scaleShape.data(), scaleShape.size(), scaleDtype, scaleStride.data(), 0,
                                             ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), scaleDevice);

    // outWeight: INT4, NZ_C0_16, storage shape = (ceil(N/16), ceil(K/16), 16, 16) (N-first)
    int64_t outK = (K + 15) / 16;
    int64_t outN = (N + 15) / 16;
    std::vector<int64_t> outWeightViewShape = {K, N};
    std::vector<int64_t> outWeightStorageShape = {outN, outK, 16, 16};
    std::vector<int64_t> outWeightViewStride = {N, 1};
    std::vector<int64_t> outWeightStorageStride = {outN * 16 * 16, 16 * 16, 16, 1};
    uint64_t outWeightSize = outK * outN * 16 * 16;
    void* outWeightDevice = nullptr;
    aclrtMalloc(&outWeightDevice, outWeightSize, ACL_MEM_MALLOC_HUGE_FIRST);

    aclTensor* outWeight = aclCreateTensor(outWeightViewShape.data(), outWeightViewShape.size(), ACL_INT4,
                                           outWeightViewStride.data(), 0, ACL_FORMAT_FRACTAL_NZ_C0_16,
                                           outWeightStorageShape.data(), outWeightStorageShape.size(), outWeightDevice);

    // outWeightScale: FP16, shape=(N,)
    void* outScaleDevice = nullptr;
    aclrtMalloc(&outScaleDevice, scaleSize, ACL_MEM_MALLOC_HUGE_FIRST);

    aclTensor* outWeightScale = aclCreateTensor(scaleShape.data(), scaleShape.size(), scaleDtype, scaleStride.data(), 0,
                                                ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), outScaleDevice);

    // preprocess GetWorkspaceSize
    uint64_t preprocessWorkspaceSize = 0;
    aclOpExecutor* preprocessExecutor = nullptr;
    aclnnStatus status = aclnnWeightQuantPreprocessGetWorkspaceSize(
        weight, weightScale, nullptr, nullptr, xDtype, xScaleDtype, kGroupSize, outWeight, outWeightScale, nullptr,
        nullptr, &preprocessWorkspaceSize, &preprocessExecutor);

    if (status != ACL_SUCCESS) {
        std::cerr << "preprocess GetWorkspaceSize failed: " << status << std::endl;
        return 1;
    }
    std::cout << "preprocess workspaceSize=" << preprocessWorkspaceSize << std::endl;

    // preprocess Execute
    void* preprocessWorkspace = nullptr;
    if (preprocessWorkspaceSize > 0) {
        aclrtMalloc(&preprocessWorkspace, preprocessWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    status = aclnnWeightQuantPreprocess(preprocessWorkspace, preprocessWorkspaceSize, preprocessExecutor, stream);
    if (status != ACL_SUCCESS) {
        std::cerr << "preprocess Execute failed: " << status << std::endl;
        return 1;
    }
    aclrtSynchronizeStream(stream);
    std::cout << "preprocess PASS" << std::endl;

    // ========== Step 2: wqbmmv2 ==========
    // x: FP16, shape=(M, K)
    std::vector<int64_t> xShape = {M, K};
    std::vector<int64_t> xStride = {K, 1};
    uint64_t xSize = M * K * 2;
    void* xDevice = nullptr;
    aclrtMalloc(&xDevice, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(xDevice, xSize, 0, xSize);

    aclTensor* x = aclCreateTensor(xShape.data(), xShape.size(), xDtype, xStride.data(), 0, ACL_FORMAT_ND, nullptr, 0,
                                   xDevice);

    // antiquantScale: FP16, shape=(1, N) - per-channel
    std::vector<int64_t> antiquantScaleShape = {1, N};
    std::vector<int64_t> antiquantScaleStride = {N, 1};
    uint64_t antiquantScaleSize = N * 2;
    void* antiquantScaleDevice = nullptr;
    aclrtMalloc(&antiquantScaleDevice, antiquantScaleSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(antiquantScaleDevice, antiquantScaleSize, 0, antiquantScaleSize);

    aclTensor* antiquantScale = aclCreateTensor(antiquantScaleShape.data(), antiquantScaleShape.size(), scaleDtype,
                                                antiquantScaleStride.data(), 0, ACL_FORMAT_ND, nullptr, 0,
                                                antiquantScaleDevice);

    // y: FP16, shape=(M, N)
    std::vector<int64_t> yShape = {M, N};
    std::vector<int64_t> yStride = {N, 1};
    uint64_t ySize = M * N * 2;
    void* yDevice = nullptr;
    aclrtMalloc(&yDevice, ySize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(yDevice, ySize, 0, ySize);

    aclTensor* y = aclCreateTensor(yShape.data(), yShape.size(), xDtype, yStride.data(), 0, ACL_FORMAT_ND, nullptr, 0,
                                   yDevice);

    // wqbmmv2 GetWorkspaceSize
    // use outWeight (preprocessed) as weight input to wqbmmv2
    uint64_t wqbmmWorkspaceSize = 0;
    aclOpExecutor* wqbmmExecutor = nullptr;
    status = aclnnWeightQuantBatchMatmulNzGetWorkspaceSize(x, outWeight, outWeightScale, nullptr, nullptr, nullptr,
                                                           nullptr, antiquantGroupSize, y, &wqbmmWorkspaceSize,
                                                           &wqbmmExecutor);

    if (status != ACL_SUCCESS) {
        std::cerr << "wqbmmNz GetWorkspaceSize failed: " << status << std::endl;
        return 1;
    }
    std::cout << "wqbmmNz workspaceSize=" << wqbmmWorkspaceSize << std::endl;

    // wqbmmv2 Execute
    void* wqbmmWorkspace = nullptr;
    if (wqbmmWorkspaceSize > 0) {
        aclrtMalloc(&wqbmmWorkspace, wqbmmWorkspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }

    status = aclnnWeightQuantBatchMatmulNz(wqbmmWorkspace, wqbmmWorkspaceSize, wqbmmExecutor, stream);
    if (status != ACL_SUCCESS) {
        std::cerr << "wqbmmNz Execute failed: " << status << std::endl;
        return 1;
    }
    aclrtSynchronizeStream(stream);
    std::cout << "wqbmmNz PASS" << std::endl;

    std::cout << "=== END-TO-END PASS ===" << std::endl;

    // cleanup
    aclDestroyTensor(weight);
    aclDestroyTensor(weightScale);
    aclDestroyTensor(outWeight);
    aclDestroyTensor(outWeightScale);
    aclDestroyTensor(x);
    aclDestroyTensor(antiquantScale);
    aclDestroyTensor(y);
    if (preprocessWorkspace)
        aclrtFree(preprocessWorkspace);
    if (wqbmmWorkspace)
        aclrtFree(wqbmmWorkspace);
    aclrtFree(weightDevice);
    aclrtFree(scaleDevice);
    aclrtFree(outWeightDevice);
    aclrtFree(outScaleDevice);
    aclrtFree(xDevice);
    aclrtFree(antiquantScaleDevice);
    aclrtFree(yDevice);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    return 0;
}
