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

/**
 * @file test_aclnn_shrink.cpp
 * @brief Example of aclnnShrink usage
 *
 * Demonstrates the two-phase ACLNN API for the Shrink operator:
 * 1. aclnnShrinkGetWorkspaceSize - compute workspace size
 * 2. aclnnShrink - execute computation
 */

#include "aclnn_shrink.h"
#include "acl/acl.h"
#include <cstdio>
#include <cstring>
#include <cmath>

#define CHECK_ACL(expr)                                              \
    do {                                                             \
        auto ret = (expr);                                           \
        if (ret != ACL_SUCCESS) {                                    \
            printf("[ERROR] %s failed, ret=%d at %s:%d\n", #expr,    \
                   ret, __FILE__, __LINE__);                         \
            return -1;                                               \
        }                                                            \
    } while (0)

static void shrink_golden(const float* input, float* output,
                          int64_t num_elements, float lambd, float bias)
{
    for (int64_t i = 0; i < num_elements; ++i) {
        float val = input[i];
        if (val > lambd) {
            output[i] = val - bias;
        } else if (val < -lambd) {
            output[i] = val + bias;
        } else {
            output[i] = 0.0f;
        }
    }
}

int main()
{
    const int64_t dim_size = 12;
    const int64_t num_elements = dim_size * dim_size;
    const float lambd = 1.0f;
    const float bias = 1.0f;

    printf("Initializing ACL environment...\n");
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(0));

    float host_input[num_elements];
    for (int64_t i = 0; i < num_elements; ++i) {
        host_input[i] = static_cast<float>((i % 7) - 3);
    }

    float golden[num_elements];
    shrink_golden(host_input, golden, num_elements, lambd, bias);

    printf("Input sample (first 10): ");
    for (int i = 0; i < 10; i++) {
        printf("%.1f ", host_input[i]);
    }
    printf("\n");

    void* dev_input = nullptr;
    CHECK_ACL(aclrtMalloc(&dev_input, num_elements * sizeof(float),
                          ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(dev_input, num_elements * sizeof(float),
                          host_input, num_elements * sizeof(float),
                          ACL_MEMCPY_HOST_TO_DEVICE));

    void* dev_output = nullptr;
    CHECK_ACL(aclrtMalloc(&dev_output, num_elements * sizeof(float),
                          ACL_MEM_MALLOC_HUGE_FIRST));

    int64_t dims[] = {dim_size, dim_size};
    int64_t strides[] = {dim_size, 1};
    aclTensor* self = aclCreateTensor(dims, 2, ACL_FLOAT, strides, 0,
                                       ACL_FORMAT_ND, dims, 2, dev_input);
    aclTensor* out = aclCreateTensor(dims, 2, ACL_FLOAT, strides, 0,
                                      ACL_FORMAT_ND, dims, 2, dev_output);

    if (self == nullptr || out == nullptr) {
        printf("[ERROR] Failed to create tensors\n");
        return -1;
    }

    printf("Calling aclnnShrinkGetWorkspaceSize...\n");
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus status = aclnnShrinkGetWorkspaceSize(self, lambd, bias, out,
                                                      &workspace_size, &executor);
    if (status != ACL_SUCCESS) {
        printf("[ERROR] aclnnShrinkGetWorkspaceSize failed: %d\n", status);
        return -1;
    }
    printf("Workspace size: %lu bytes\n", (unsigned long)workspace_size);

    void* workspace = nullptr;
    if (workspace_size > 0) {
        CHECK_ACL(aclrtMalloc(&workspace, workspace_size,
                              ACL_MEM_MALLOC_HUGE_FIRST));
    }

    printf("Calling aclnnShrink...\n");
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    status = aclnnShrink(workspace, workspace_size, executor, stream);
    if (status != ACL_SUCCESS) {
        printf("[ERROR] aclnnShrink failed: %d\n", status);
        return -1;
    }

    CHECK_ACL(aclrtSynchronizeStream(stream));

    float host_output[num_elements];
    CHECK_ACL(aclrtMemcpy(host_output, num_elements * sizeof(float),
                          dev_output, num_elements * sizeof(float),
                          ACL_MEMCPY_DEVICE_TO_HOST));

    printf("Output sample (first 10): ");
    for (int i = 0; i < 10; i++) {
        printf("%.1f ", host_output[i]);
    }
    printf("\n");

    int pass = 1;
    float max_err = 0.0f;
    for (int64_t i = 0; i < num_elements; ++i) {
        float err = fabsf(host_output[i] - golden[i]);
        if (err > max_err) max_err = err;
        if (err > 1e-5f) {
            pass = 0;
        }
    }

    if (pass) {
        printf("=== RESULT: PASS (max error = %.6e) ===\n", max_err);
    } else {
        printf("=== RESULT: FAIL (max error = %.6e) ===\n", max_err);
    }

    if (workspace != nullptr) {
        aclrtFree(workspace);
    }
    aclrtFree(dev_input);
    aclrtFree(dev_output);
    aclDestroyTensor(self);
    aclDestroyTensor(out);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();

    printf("Cleanup done.\n");
    return pass ? 0 : 1;
}
