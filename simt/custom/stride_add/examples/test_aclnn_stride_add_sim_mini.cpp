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
 * test_aclnn_stride_add_sim_mini.cpp
 * Minimal simulation test for StrideAdd - 3 small test cases for fast cannsim verification.
 */

#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdio>

#include "acl/acl.h"
#include "aclnn_stride_add.h"

static int64_t TotalElements(const std::vector<int64_t>& shape) {
    int64_t total = 1;
    for (auto d : shape) total *= d;
    return total;
}

static void StrideAddGolden(
    const float* x1, const float* x2, float* y,
    int64_t N, int64_t C1_x1, int64_t C1_x2, int64_t c1_len,
    int64_t H, int64_t W, int64_t C0,
    int64_t x1_c1_offset, int64_t x2_c1_offset)
{
    int64_t hwC0Size = H * W * C0;
    for (int64_t n = 0; n < N; n++) {
        for (int64_t c = 0; c < c1_len; c++) {
            int64_t x1Off = n * C1_x1 * hwC0Size + (x1_c1_offset + c) * hwC0Size;
            int64_t x2Off = n * C1_x2 * hwC0Size + (x2_c1_offset + c) * hwC0Size;
            int64_t yOff = n * c1_len * hwC0Size + c * hwC0Size;
            for (int64_t idx = 0; idx < hwC0Size; idx++) {
                y[yOff + idx] = x1[x1Off + idx] + x2[x2Off + idx];
            }
        }
    }
}

static aclTensor* CreateAclTensorWithData(const std::vector<float>& data,
                                           const std::vector<int64_t>& shape,
                                           aclDataType dtype,
                                           void** outDeviceBuf) {
    int64_t total = TotalElements(shape);
    size_t dataSize = total * sizeof(float);

    void* deviceData = nullptr;
    aclError ret = aclrtMalloc(&deviceData, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return nullptr;
    aclrtMemcpy(deviceData, dataSize, data.data(), dataSize, ACL_MEMCPY_HOST_TO_DEVICE);

    std::vector<int64_t> strides(shape.size());
    int64_t stride = 1;
    for (size_t i = shape.size(); i > 0; i--) { strides[i-1] = stride; stride *= shape[i-1]; }

    aclTensor* tensor = aclCreateTensor(shape.data(), shape.size(), dtype,
                                          strides.data(), 0, ACL_FORMAT_ND,
                                          nullptr, 0, deviceData);
    *outDeviceBuf = deviceData;
    return tensor;
}

static aclTensor* CreateEmptyAclTensor(const std::vector<int64_t>& shape,
                                         aclDataType dtype,
                                         void** outDeviceBuf) {
    int64_t total = TotalElements(shape);
    size_t dataSize = total * sizeof(float);

    void* deviceData = nullptr;
    aclError ret = aclrtMalloc(&deviceData, dataSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) return nullptr;
    aclrtMemset(deviceData, dataSize, 0, dataSize);

    std::vector<int64_t> strides(shape.size());
    int64_t stride = 1;
    for (size_t i = shape.size(); i > 0; i--) { strides[i-1] = stride; stride *= shape[i-1]; }

    aclTensor* tensor = aclCreateTensor(shape.data(), shape.size(), dtype,
                                          strides.data(), 0, ACL_FORMAT_ND,
                                          nullptr, 0, deviceData);
    *outDeviceBuf = deviceData;
    return tensor;
}

static std::vector<float> GetTensorDataAsFloat(void* deviceBuf, int64_t totalElements) {
    std::vector<float> result(totalElements);
    size_t dataSize = totalElements * sizeof(float);
    void* hostBuf = malloc(dataSize);
    aclrtMemcpy(hostBuf, dataSize, deviceBuf, dataSize, ACL_MEMCPY_DEVICE_TO_HOST);
    memcpy(result.data(), hostBuf, dataSize);
    free(hostBuf);
    return result;
}

int main() {
    aclError ret = aclInit(nullptr);
    if (ret != ACL_SUCCESS) { printf("aclInit failed: %d\n", ret); return -1; }

    int32_t deviceId = 0;
    aclrtContext context;
    ret = aclrtCreateContext(&context, deviceId);
    if (ret != ACL_SUCCESS) { aclFinalize(); return -1; }
    ret = aclrtSetCurrentContext(context);

    aclrtStream stream;
    ret = aclrtCreateStream(&stream);
    if (ret != ACL_SUCCESS) { aclrtDestroyContext(context); aclFinalize(); return -1; }

    printf("\n===== StrideAdd Mini Simulation Test =====\n");
    printf("Total test cases: 3 (minimal for fast cannsim)\n\n");

    constexpr int64_t C0 = 16;

    struct MiniCase {
        std::string name;
        std::vector<int64_t> x1Shape;
        std::vector<int64_t> x2Shape;
        std::vector<int64_t> yShape;
        int64_t x1_c1_offset;
        int64_t x2_c1_offset;
        int64_t c1_len;
        std::vector<float> x1Data;
        std::vector<float> x2Data;
    };

    // Case 1: FP32, same C1, offset=0, c1_len=full
    // x1=(1,4,1,1,16), x2=(1,4,1,1,16), y=(1,4,1,1,16)
    std::vector<float> x1_64(64, 0.0f);
    for (int64_t i = 0; i < 64; i++) x1_64[i] = static_cast<float>(i) * 0.1f;
    std::vector<float> x2_64(64, 0.0f);
    for (int64_t i = 0; i < 64; i++) x2_64[i] = static_cast<float>(i) * 0.2f;

    // Case 2: FP32, same C1, partial slice
    // x1=(1,4,1,1,16), x2=(1,4,1,1,16), y=(1,2,1,1,16), off1=1, off2=0, c1_len=2
    std::vector<float> x1_32(64, 0.0f);
    for (int64_t i = 0; i < 64; i++) x1_32[i] = static_cast<float>(i) * 0.3f - 1.0f;
    std::vector<float> x2_32(64, 0.0f);
    for (int64_t i = 0; i < 64; i++) x2_32[i] = static_cast<float>(i) * 0.15f;

    // Case 3: FP32, diff C1
    // x1=(1,8,1,1,16), x2=(1,12,1,1,16), y=(1,4,1,1,16), off1=2, off2=4, c1_len=4
    std::vector<float> x1_128(128, 0.0f);
    for (int64_t i = 0; i < 128; i++) x1_128[i] = static_cast<float>((i % 32) - 16) * 0.1f;
    std::vector<float> x2_192(192, 0.0f);
    for (int64_t i = 0; i < 192; i++) x2_192[i] = static_cast<float>((i % 48) - 24) * 0.05f;

    std::vector<MiniCase> cases = {
        {"full_slice_fp32", {1,4,1,1,C0}, {1,4,1,1,C0}, {1,4,1,1,C0}, 0, 0, 4, x1_64, x2_64},
        {"partial_fp32",    {1,4,1,1,C0}, {1,4,1,1,C0}, {1,2,1,1,C0}, 1, 0, 2, x1_32, x2_32},
        {"diff_c1_fp32",    {1,8,1,1,C0}, {1,12,1,1,C0}, {1,4,1,1,C0}, 2, 4, 4, x1_128, x2_192},
    };

    int passCount = 0;
    int failCount = 0;

    for (size_t ci = 0; ci < cases.size(); ci++) {
        const auto& tc = cases[ci];
        int64_t N = tc.x1Shape[0], C1_x1 = tc.x1Shape[1], H = tc.x1Shape[2], W = tc.x1Shape[3];
        int64_t C1_x2 = tc.x2Shape[1];
        int64_t yTotal = TotalElements(tc.yShape);

        printf("[CASE %zu] %s: x1=(%ld,%ld,%ld,%ld,16) x2=(%ld,%ld,%ld,%ld,16) "
               "off1=%ld off2=%ld c1_len=%ld\n",
               ci, tc.name.c_str(), N, C1_x1, H, W, N, C1_x2, H, W,
               tc.x1_c1_offset, tc.x2_c1_offset, tc.c1_len);

        void* x1Buf = nullptr;
        aclTensor* x1Tensor = CreateAclTensorWithData(tc.x1Data, tc.x1Shape, ACL_FLOAT, &x1Buf);
        void* x2Buf = nullptr;
        aclTensor* x2Tensor = CreateAclTensorWithData(tc.x2Data, tc.x2Shape, ACL_FLOAT, &x2Buf);
        void* yBuf = nullptr;
        aclTensor* yTensor = CreateEmptyAclTensor(tc.yShape, ACL_FLOAT, &yBuf);

        if (!x1Tensor || !x2Tensor || !yTensor) {
            printf("  [FAIL] Failed to create tensors\n");
            failCount++;
            if (x1Buf) aclrtFree(x1Buf); if (x1Tensor) aclDestroyTensor(x1Tensor);
            if (x2Buf) aclrtFree(x2Buf); if (x2Tensor) aclDestroyTensor(x2Tensor);
            if (yBuf) aclrtFree(yBuf); if (yTensor) aclDestroyTensor(yTensor);
            continue;
        }

        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;

        aclnnStatus wsRet = aclnnStrideAddGetWorkspaceSize(
            x1Tensor, x2Tensor,
            tc.x1_c1_offset, tc.x2_c1_offset, tc.c1_len,
            yTensor, &workspaceSize, &executor);

        if (wsRet != 0) {
            printf("  [FAIL] GetWorkspaceSize returned %d\n", wsRet);
            failCount++;
            aclrtFree(x1Buf); aclDestroyTensor(x1Tensor);
            aclrtFree(x2Buf); aclDestroyTensor(x2Tensor);
            aclrtFree(yBuf); aclDestroyTensor(yTensor);
            continue;
        }

        printf("  workspaceSize=%lu\n", (unsigned long)workspaceSize);

        void* workspace = nullptr;
        if (workspaceSize > 0) aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);

        aclnnStatus execRet = aclnnStrideAdd(workspace, workspaceSize, executor, stream);
        if (execRet != 0) {
            printf("  [FAIL] aclnnStrideAdd returned %d\n", execRet);
            failCount++;
            if (workspace) aclrtFree(workspace);
            aclrtFree(x1Buf); aclDestroyTensor(x1Tensor);
            aclrtFree(x2Buf); aclDestroyTensor(x2Tensor);
            aclrtFree(yBuf); aclDestroyTensor(yTensor);
            continue;
        }

        ret = aclrtSynchronizeStream(stream);
        if (ret != ACL_SUCCESS) {
            printf("  [FAIL] SynchronizeStream returned %d\n", ret);
            failCount++;
            if (workspace) aclrtFree(workspace);
            aclrtFree(x1Buf); aclDestroyTensor(x1Tensor);
            aclrtFree(x2Buf); aclDestroyTensor(x2Tensor);
            aclrtFree(yBuf); aclDestroyTensor(yTensor);
            continue;
        }

        std::vector<float> actualData = GetTensorDataAsFloat(yBuf, yTotal);

        std::vector<float> goldenData(yTotal);
        StrideAddGolden(tc.x1Data.data(), tc.x2Data.data(), goldenData.data(),
                        N, C1_x1, C1_x2, tc.c1_len, H, W, 16,
                        tc.x1_c1_offset, tc.x2_c1_offset);

        float maxAbsErr = 0.0f;
        int64_t mismatches = 0;
        constexpr float TOL = 1e-3f;

        for (int64_t i = 0; i < yTotal; i++) {
            float diff = std::fabs(actualData[i] - goldenData[i]);
            maxAbsErr = std::max(maxAbsErr, diff);
            if (diff > TOL) mismatches++;
        }

        const char* status = (mismatches == 0) ? "PASS" : "FAIL";
        printf("  [%s] maxAbsErr=%.6e mismatches=%ld/%ld\n",
               status, maxAbsErr, (long)mismatches, (long)yTotal);

        if (mismatches == 0) passCount++;
        else failCount++;

        if (workspace) aclrtFree(workspace);
        aclrtFree(x1Buf); aclDestroyTensor(x1Tensor);
        aclrtFree(x2Buf); aclDestroyTensor(x2Tensor);
        aclrtFree(yBuf); aclDestroyTensor(yTensor);

        printf("\n");
    }

    printf("===== Summary =====\n");
    printf("Total: %zu  PASS: %d  FAIL: %d\n", cases.size(), passCount, failCount);

    aclrtDestroyStream(stream);
    aclrtDestroyContext(context);
    aclFinalize();

    return (failCount > 0) ? 1 : 0;
}