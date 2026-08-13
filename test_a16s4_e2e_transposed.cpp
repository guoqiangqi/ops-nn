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
 * A16S4 INT4 NZ 路径转置 weight 拒绝测试（负向）
 * SRS 已确认事项 5/11: Ascend 950 平台 A16S4 NZ 场景仅支持非转置 weight
 * (strides [N, 1])，转置 weight 必须返回 ACLNN_ERR_PARAM_INVALID。
 *
 * 用例:
 *   1. 转置 weight ([K,N] strides [1,K]) + NZ_C0_16 输出 (per-channel) -> 期望 161002
 *   2. 转置 weight + NZ_C0_16 输出 (per-group scale [G,N])          -> 期望 161002
 *   3. 非转置 weight + NZ_C0_16 输出 (per-channel)                   -> 期望成功(正向对照)
 */
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnn_weight_quant_preprocess.h"

#define CHECK_RET(cond, msg)                            \
    do {                                                \
        if (!(cond)) {                                  \
            std::cerr << "ERROR: " << msg << std::endl; \
            return 1;                                   \
        }                                               \
    } while (0)

#define CHECK_ACL(ret, msg)                                                      \
    do {                                                                         \
        if ((ret) != ACL_SUCCESS) {                                              \
            std::cerr << "ACL ERROR: " << msg << ", ret=" << (ret) << std::endl; \
            return 1;                                                            \
        }                                                                        \
    } while (0)

static constexpr int ACLNN_ERR_PARAM_INVALID_EXPECTED = 161002;

// 返回 preprocess GetWorkspaceSize 的返回码
int RunPreprocess(int64_t K, int64_t N, bool transposedWeight, int64_t groupSize)
{
    int64_t G = (groupSize > 0) ? (K / groupSize) : 1;

    void *weightDevice = nullptr, *scaleDevice = nullptr, *outWeightDevice = nullptr, *outScaleDevice = nullptr;
    CHECK_ACL(aclrtMalloc(&weightDevice, K * N / 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc weight");
    CHECK_ACL(aclrtMalloc(&scaleDevice, G * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc scale");
    int64_t outWeightBytes = ((K + 15) / 16) * ((N + 15) / 16) * 16 * 16 / 2;
    CHECK_ACL(aclrtMalloc(&outWeightDevice, outWeightBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outWeight");
    CHECK_ACL(aclrtMalloc(&outScaleDevice, G * N * 2, ACL_MEM_MALLOC_HUGE_FIRST), "malloc outScale");

    std::vector<int64_t> weightShape = {K, N};
    std::vector<int64_t> weightStride = transposedWeight ? std::vector<int64_t>{1, K} : std::vector<int64_t>{N, 1};
    aclTensor* weightTensor = aclCreateTensor(weightShape.data(), weightShape.size(), ACL_INT4, weightStride.data(), 0,
                                              ACL_FORMAT_ND, weightShape.data(), weightShape.size(), weightDevice);

    std::vector<int64_t> scaleShape = (groupSize > 0) ? std::vector<int64_t>{G, N} : std::vector<int64_t>{N};
    std::vector<int64_t> scaleStride = (groupSize > 0) ? std::vector<int64_t>{N, 1} : std::vector<int64_t>{1};
    aclTensor* scaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_FLOAT16, scaleStride.data(), 0,
                                             ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), scaleDevice);

    std::vector<int64_t> outWeightViewShape = {K, N};
    std::vector<int64_t> outWeightStorageShape = {(N + 15) / 16, (K + 15) / 16, 16, 16};
    aclTensor* outWeightTensor = aclCreateTensor(outWeightViewShape.data(), outWeightViewShape.size(), ACL_INT4,
                                                 nullptr, 0, ACL_FORMAT_FRACTAL_NZ_C0_16, outWeightStorageShape.data(),
                                                 outWeightStorageShape.size(), outWeightDevice);

    aclTensor* outScaleTensor = aclCreateTensor(scaleShape.data(), scaleShape.size(), ACL_FLOAT16, scaleStride.data(),
                                                0, ACL_FORMAT_ND, scaleShape.data(), scaleShape.size(), outScaleDevice);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnWeightQuantPreprocessGetWorkspaceSize(weightTensor, scaleTensor, nullptr, nullptr, ACL_FLOAT16,
                                                          ACL_DT_UNDEFINED, groupSize, outWeightTensor, outScaleTensor,
                                                          nullptr, nullptr, &workspaceSize, &executor);

    aclDestroyTensor(weightTensor);
    aclDestroyTensor(scaleTensor);
    aclDestroyTensor(outWeightTensor);
    aclDestroyTensor(outScaleTensor);
    aclrtFree(weightDevice);
    aclrtFree(scaleDevice);
    aclrtFree(outWeightDevice);
    aclrtFree(outScaleDevice);
    return static_cast<int>(ret);
}

int ExpectResult(const char* name, int actual, int expected)
{
    if (actual == expected) {
        std::cout << "✓ " << name << ": got expected ret=" << actual << std::endl;
        return 0;
    }
    std::cerr << "✗ " << name << ": expected ret=" << expected << ", got " << actual << std::endl;
    return 1;
}

int main()
{
    std::cout << "=== A16S4 INT4 NZ Transposed-Weight Rejection Test ===" << std::endl;

    CHECK_ACL(aclInit(nullptr), "aclInit");
    CHECK_ACL(aclrtSetDevice(0), "aclrtSetDevice");

    int ret = 0;

    // 1. per-channel + 转置 weight -> 期望 161002
    ret |= ExpectResult("per-channel NZ + transposed weight", RunPreprocess(256, 128, true, 0),
                        ACLNN_ERR_PARAM_INVALID_EXPECTED);

    // 2. per-group + 转置 weight -> 期望 161002
    ret |= ExpectResult("per-group NZ + transposed weight", RunPreprocess(256, 128, true, 64),
                        ACLNN_ERR_PARAM_INVALID_EXPECTED);

    // 3. per-channel + 非转置 weight -> 期望成功(正向对照)
    ret |= ExpectResult("per-channel NZ + non-transposed weight", RunPreprocess(256, 128, false, 0), 0);

    // 4. per-group + 非转置 weight -> 期望成功(正向对照)
    ret |= ExpectResult("per-group NZ + non-transposed weight", RunPreprocess(256, 128, false, 64), 0);

    aclrtResetDevice(0);
    aclFinalize();

    if (ret == 0) {
        std::cout << "\n========== ALL NEGATIVE/CONTROL TESTS PASSED ==========" << std::endl;
        return 0;
    }
    std::cerr << "\n========== SOME TESTS FAILED ==========" << std::endl;
    return 1;
}
