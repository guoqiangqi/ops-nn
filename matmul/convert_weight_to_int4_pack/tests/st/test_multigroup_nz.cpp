/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Standalone device regression. Pass the NZ C0 (16 or 32 on 950, 64 on 910B) as argv[1].
// Compile with the built operator API library, libnnopbase and libascendcl.
#include <acl/acl.h>
#include <aclnnop/aclnn_convert_weight_to_int4_pack.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { auto rc = (call); if (rc != 0) { \
    std::fprintf(stderr, "%s failed: %d\n", #call, static_cast<int>(rc)); std::exit(1); \
} } while (0)

static void Test(int64_t groups, int64_t k, int64_t n, int64_t c0)
{
    const int64_t nBytes = n / 2;
    const int64_t c0Bytes = c0 / 2;
    const int64_t k1 = (k + 15) / 16;
    const int64_t n1 = (nBytes + c0Bytes - 1) / c0Bytes;
    const size_t groupBytes = n1 * k1 * 16 * c0Bytes;
    const size_t totalBytes = groups * groupBytes;
    std::vector<int32_t> input(groups * k * n);
    std::vector<uint8_t> expected(totalBytes, 0), actual(totalBytes, 0);
    for (int64_t g = 0; g < groups; ++g) {
        for (int64_t row = 0; row < k; ++row) {
            for (int64_t col = 0; col < n; ++col) {
                input[(g * k + row) * n + col] = (g * 5 + row * 3 + col) % 16;
            }
            for (int64_t col = 0; col < nBytes; ++col) {
                const size_t src = (g * k + row) * n + col * 2;
                const size_t dst = g * groupBytes + (col / c0Bytes) * k1 * 16 * c0Bytes +
                                   (row / 16) * 16 * c0Bytes + (row % 16) * c0Bytes + col % c0Bytes;
                expected[dst] = static_cast<uint8_t>(input[src] | (input[src + 1] << 4));
            }
        }
    }
    void *inputDev = nullptr, *outputDev = nullptr;
    CHECK(aclrtMalloc(&inputDev, input.size() * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&outputDev, totalBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMemcpy(inputDev, input.size() * sizeof(int32_t), input.data(), input.size() * sizeof(int32_t),
                      ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemset(outputDev, totalBytes, 0xCC, totalBytes));
    int64_t view[] = {groups, k, n};
    int64_t storage[] = {groups, n1, k1, 16, c0};
    aclTensor* weight = aclCreateTensor(view, 3, ACL_INT32, nullptr, 0, ACL_FORMAT_ND, view, 3, inputDev);
    aclTensor* packed = aclCreateTensor(view, 3, ACL_INT4, nullptr, 0, ACL_FORMAT_FRACTAL_NZ, storage, 5, outputDev);
    if (weight == nullptr || packed == nullptr) std::exit(1);
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    CHECK(aclnnConvertWeightToINT4PackGetWorkspaceSize(weight, packed, &workspaceSize, &executor));
    CHECK(aclrtMemcpy(actual.data(), totalBytes, outputDev, totalBytes, ACL_MEMCPY_DEVICE_TO_HOST));
    for (size_t i = 0; i < totalBytes; ++i) {
        if (actual[i] != expected[i]) {
            std::fprintf(stderr, "g=%ld k=%ld n=%ld c0=%ld byte=%zu: got %u expected %u\n",
                         groups, k, n, c0, i, actual[i], expected[i]);
            std::exit(1);
        }
    }
    std::printf("PASS g=%ld k=%ld n=%ld c0=%ld\n", groups, k, n, c0);
    aclDestroyTensor(weight);
    aclDestroyTensor(packed);
    CHECK(aclrtFree(inputDev));
    CHECK(aclrtFree(outputDev));
}

int main(int argc, char** argv)
{
    const int64_t c0 = argc > 1 ? std::strtoll(argv[1], nullptr, 10) : 16;
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    for (int64_t k : {16, 17, 33}) {
        for (int64_t n : {16, 48, 128}) Test(3, k, n, c0);
    }
    CHECK(aclrtResetDevice(0));
    CHECK(aclFinalize());
}
