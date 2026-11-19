/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Standalone device regression for Ascend A2/A3. Pass the device ID as argv[1].
// Compile with the built operator API library, libopapi, libnnopbase and libascendcl.
#include <acl/acl.h>
#include <aclnnop/aclnn_batchmatmul_quant.h>
#include <aclnnop/aclnn_trans_quant_param.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { auto rc = (call); if (rc != 0) { \
    std::fprintf(stderr, "%s failed: %d\n", #call, static_cast<int>(rc)); std::exit(1); \
} } while (0)

static void* DeviceCopy(const void* data, size_t bytes)
{
    void* result = nullptr;
    CHECK(aclrtMalloc(&result, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(result, bytes, data, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    return result;
}

static uint64_t QuantParam(float scale)
{
    float offset = 0;
    uint64_t* packed = nullptr;
    uint64_t size = 0;
    CHECK(aclnnTransQuantParam(&scale, 1, &offset, 1, &packed, &size));
    if (packed == nullptr || size == 0) std::exit(1);
    return packed[0];
}

static void Test(uint64_t logical, uint64_t padding, int8_t expected, bool noncontiguous, aclrtStream stream)
{
    constexpr int64_t m = 16, k = 16, n = 32;
    std::vector<uint16_t> x1(m * k, 0x3c00), x2(k * n, 0x3c00);
    std::vector<uint64_t> quant(noncontiguous ? n * 2 : n, logical);
    if (noncontiguous) {
        for (int i = 0; i < n; ++i) quant[i * 2 + 1] = padding;
    }
    std::vector<int8_t> output(m * n, 127);
    void* d1 = DeviceCopy(x1.data(), x1.size() * sizeof(uint16_t));
    void* d2 = DeviceCopy(x2.data(), x2.size() * sizeof(uint16_t));
    void* dq = DeviceCopy(quant.data(), quant.size() * sizeof(uint64_t));
    void* dout = DeviceCopy(output.data(), output.size());
    int64_t shape1[] = {m, k}, shape2[] = {k, n}, shapeOut[] = {m, n};
    int64_t qshape[] = {n}, qstorage[] = {static_cast<int64_t>(quant.size())};
    int64_t qstride[] = {noncontiguous ? 2 : 1};
    aclTensor* t1 = aclCreateTensor(shape1, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, shape1, 2, d1);
    aclTensor* t2 = aclCreateTensor(shape2, 2, ACL_FLOAT16, nullptr, 0, ACL_FORMAT_ND, shape2, 2, d2);
    aclTensor* tq = aclCreateTensor(qshape, 1, ACL_UINT64, qstride, 0, ACL_FORMAT_ND, qstorage, 1, dq);
    aclTensor* out = aclCreateTensor(shapeOut, 2, ACL_INT8, nullptr, 0, ACL_FORMAT_ND, shapeOut, 2, dout);
    if (!t1 || !t2 || !tq || !out) std::exit(1);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CHECK(aclnnBatchMatmulQuantGetWorkspaceSize(t1, t2, tq, nullptr, false, false, out, &workspaceSize, &executor));
    void* workspace = nullptr;
    if (workspaceSize) CHECK(aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclnnBatchMatmulQuant(workspace, workspaceSize, executor, stream));
    CHECK(aclrtSynchronizeStream(stream));
    CHECK(aclrtMemcpy(output.data(), output.size(), dout, output.size(), ACL_MEMCPY_DEVICE_TO_HOST));
    for (size_t i = 0; i < output.size(); ++i) {
        if (output[i] != expected) {
            std::fprintf(stderr, "stride=%d index=%zu: got %d expected %d\n", noncontiguous ? 2 : 1, i,
                         output[i], expected);
            std::exit(1);
        }
    }
    std::printf("PASS stride=%d output=%d\n", noncontiguous ? 2 : 1, expected);
    aclDestroyTensor(t1); aclDestroyTensor(t2); aclDestroyTensor(tq); aclDestroyTensor(out);
    CHECK(aclrtFree(d1)); CHECK(aclrtFree(d2)); CHECK(aclrtFree(dq)); CHECK(aclrtFree(dout));
    if (workspace) CHECK(aclrtFree(workspace));
}

int main(int argc, char** argv)
{
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(device));
    aclrtStream stream = nullptr;
    CHECK(aclrtCreateStream(&stream));
    uint64_t a = QuantParam(0.5f), b = QuantParam(2.0f);
    Test(a, b, 8, false, stream);
    Test(a, b, 8, true, stream);
    Test(b, a, 32, false, stream);
    Test(b, a, 32, true, stream);
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(device));
    CHECK(aclFinalize());
}
