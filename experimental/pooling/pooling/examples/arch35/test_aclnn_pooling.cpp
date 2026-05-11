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
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_ops_nn_custom.h"

#define CHECK_RET(cond, expr) \
    do {                      \
        if (!(cond)) {        \
            expr;             \
        }                     \
    } while (0)

#define FAIL(msg)                         \
    do {                                  \
        printf("%s, ret=%d\n", msg, ret); \
        exit(1);                          \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

std::vector<int64_t> ComputeStrides(const std::vector<int64_t>& shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return strides;
}

struct CaseParam {
    std::string name;
    int64_t mode;
    bool globalPooling;
    int64_t windowH;
    int64_t windowW;
    int64_t strideH;
    int64_t strideW;
    int64_t padLeft;
    int64_t padRight;
    int64_t padTop;
    int64_t padBottom;
    bool ceilMode;
    std::vector<int64_t> inputShape;
    std::vector<int64_t> outputShape;
    std::vector<float> input;
    std::vector<float> expect;
};

bool RunCase(const CaseParam& param)
{
    aclError ret;
    const int64_t inputElements = GetShapeSize(param.inputShape);
    const int64_t outputElements = GetShapeSize(param.outputShape);
    const auto inputStrides = ComputeStrides(param.inputShape);
    const auto outputStrides = ComputeStrides(param.outputShape);

    void* inputDeviceAddr = nullptr;
    ret = aclrtMalloc(&inputDeviceAddr, inputElements * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, FAIL("aclrtMalloc input failed"));
    ret = aclrtMemcpy(inputDeviceAddr, inputElements * sizeof(float), param.input.data(),
        inputElements * sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, FAIL("aclrtMemcpy input H2D failed"));

    void* outputDeviceAddr = nullptr;
    ret = aclrtMalloc(&outputDeviceAddr, outputElements * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, FAIL("aclrtMalloc output failed"));

    aclTensor* input = aclCreateTensor(param.inputShape.data(), param.inputShape.size(), ACL_FLOAT,
        inputStrides.data(), 0, ACL_FORMAT_ND, param.inputShape.data(), param.inputShape.size(), inputDeviceAddr);
    CHECK_RET(input != nullptr, FAIL("aclCreateTensor input failed"));
    aclTensor* output = aclCreateTensor(param.outputShape.data(), param.outputShape.size(), ACL_FLOAT,
        outputStrides.data(), 0, ACL_FORMAT_ND, param.outputShape.data(), param.outputShape.size(), outputDeviceAddr);
    CHECK_RET(output != nullptr, FAIL("aclCreateTensor output failed"));

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnPoolingGetWorkspaceSize(input, param.mode, param.globalPooling, param.windowH, param.windowW,
        param.strideH, param.strideW, param.padLeft, param.padRight, param.padTop, param.padBottom,
        param.ceilMode, output, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, FAIL("aclnnPoolingGetWorkspaceSize failed"));

    void* workspace = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_NORMAL_ONLY);
        CHECK_RET(ret == ACL_SUCCESS, FAIL("aclrtMalloc workspace failed"));
    }

    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    CHECK_RET(ret == ACL_SUCCESS, FAIL("aclrtCreateStream failed"));

    ret = aclnnPooling(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, FAIL("aclnnPooling failed"));
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, FAIL("aclrtSynchronizeStream failed"));

    std::vector<float> actual(outputElements, 0.0f);
    ret = aclrtMemcpy(actual.data(), outputElements * sizeof(float), outputDeviceAddr,
        outputElements * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, FAIL("aclrtMemcpy output D2H failed"));

    float maxAbsDiff = 0.0f;
    for (int64_t i = 0; i < outputElements; ++i) {
        maxAbsDiff = std::max(maxAbsDiff, std::fabs(actual[i] - param.expect[i]));
    }
    const bool pass = maxAbsDiff <= 1e-5f;
    printf("%s: %s max_abs_diff=%.8f\n", param.name.c_str(), pass ? "PASS" : "FAIL", maxAbsDiff);

    if (!pass) {
        printf("Actual: ");
        for (float v : actual) {
            printf("%.4f ", v);
        }
        printf("\nExpect: ");
        for (float v : param.expect) {
            printf("%.4f ", v);
        }
        printf("\n");
    }

    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtDestroyStream(stream);
    aclDestroyTensor(input);
    aclDestroyTensor(output);
    aclrtFree(inputDeviceAddr);
    aclrtFree(outputDeviceAddr);
    return pass;
}

int main(int argc, char** argv)
{
    aclError ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, FAIL("aclInit failed"));

    ret = aclrtSetDevice(0);
    CHECK_RET(ret == ACL_SUCCESS, FAIL("aclrtSetDevice failed"));

    const std::vector<int64_t> inputShape = {1, 3, 3, 2};
    const std::vector<int64_t> outputShape = {1, 2, 2, 2};
    const std::vector<float> input = {
        1.0f, 10.0f, 2.0f, 20.0f, 3.0f, 30.0f,
        4.0f, 40.0f, 5.0f, 50.0f, 6.0f, 60.0f,
        7.0f, 70.0f, 8.0f, 80.0f, 9.0f, 90.0f,
    };

    CaseParam maxCase = {
        "max_pool_2x2_s1_fp32",
        0,
        false,
        2,
        2,
        1,
        1,
        0,
        0,
        0,
        0,
        false,
        inputShape,
        outputShape,
        input,
        {5.0f, 50.0f, 6.0f, 60.0f, 8.0f, 80.0f, 9.0f, 90.0f},
    };

    CaseParam avgCase = {
        "avg_pool_2x2_s1_fp32",
        1,
        false,
        2,
        2,
        1,
        1,
        0,
        0,
        0,
        0,
        false,
        inputShape,
        outputShape,
        input,
        {3.0f, 30.0f, 4.0f, 40.0f, 6.0f, 60.0f, 7.0f, 70.0f},
    };

    bool runMax = true;
    bool runAvg = true;
    if (argc > 1) {
        const std::string selectedCase = argv[1];
        runMax = selectedCase == "all" || selectedCase == "max";
        runAvg = selectedCase == "all" || selectedCase == "avg";
        if (!runMax && !runAvg) {
            printf("Usage: %s [all|max|avg]\n", argv[0]);
            aclrtResetDevice(0);
            aclFinalize();
            return 1;
        }
    }

    const bool maxPass = !runMax || RunCase(maxCase);
    const bool avgPass = !runAvg || RunCase(avgCase);

    aclrtResetDevice(0);
    aclFinalize();

    if (!maxPass || !avgPass) {
        return 1;
    }
    printf("run test_aclnn_pooling, execute samples success\n");
    return 0;
}
