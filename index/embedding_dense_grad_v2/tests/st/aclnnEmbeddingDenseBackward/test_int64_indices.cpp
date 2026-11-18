/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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
#include "aclnnop/aclnn_embedding_dense_backward.h"

static void Require(int rc, const char* what)
{
    if (rc != 0) {
        std::fprintf(stderr, "%s failed: %d\n", what, rc);
        std::exit(1);
    }
}
static aclTensor* Tensor(const std::vector<int64_t>& dims, aclDataType dtype, void* data)
{
    std::vector<int64_t> strides(dims.size(), 1);
    for (int i = static_cast<int>(dims.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * dims[i + 1];
    }
    return aclCreateTensor(dims.data(), dims.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, dims.data(), dims.size(),
                           data);
}
template <typename T>
struct Buffer {
    void* ptr = nullptr;
    size_t size;
    explicit Buffer(const std::vector<T>& src) : size(src.size() * sizeof(T))
    {
        Require(aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_HUGE_FIRST), "malloc");
        Require(aclrtMemcpy(ptr, size, src.data(), size, ACL_MEMCPY_HOST_TO_DEVICE), "upload");
    }
    ~Buffer() { aclrtFree(ptr); }
    void Read(std::vector<T>& dst)
    {
        Require(aclrtMemcpy(dst.data(), size, ptr, size, ACL_MEMCPY_DEVICE_TO_HOST), "download");
    }
};
static bool Run(aclrtStream stream, const char* label, int64_t width, int64_t weights, bool scale, int64_t padding,
                const std::vector<int64_t>& ids)
{
    const int64_t rows = ids.size();
    std::vector<float> grad(rows * width, 1.0f), out(weights * width, 42.0f);
    std::vector<int> count(weights, 0);
    for (auto id : ids) {
        if (id >= 0 && id < weights && id != padding) {
            ++count[id];
        }
    }
    Buffer<float> gradBuf(grad), outBuf(out);
    Buffer<int64_t> idxBuf(ids);
    auto g = Tensor({rows, width}, ACL_FLOAT, gradBuf.ptr);
    auto i = Tensor({rows}, ACL_INT64, idxBuf.ptr);
    auto o = Tensor({weights, width}, ACL_FLOAT, outBuf.ptr);
    aclOpExecutor* executor = nullptr;
    uint64_t bytes = 0;
    Require(aclnnEmbeddingDenseBackwardGetWorkspaceSize(g, i, weights, static_cast<uint64_t>(padding), scale, o, &bytes,
                                                        &executor),
            "workspace");
    void* workspace = nullptr;
    if (bytes != 0)
        Require(aclrtMalloc(&workspace, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "workspace allocation");
    Require(aclnnEmbeddingDenseBackward(workspace, bytes, executor, stream), "execute");
    Require(aclrtSynchronizeStream(stream), label);
    outBuf.Read(out);
    size_t wrong = 0;
    for (int64_t row = 0; row < weights; ++row) {
        int v = scale && count[row] != 0 ? 1 : count[row];
        float expected = static_cast<float>(v);
        for (int64_t col = 0; col < width; ++col) {
            if (out[row * width + col] != expected) {
                if (wrong == 0) {
                    printf("first mismatch row=%ld col=%ld actual=%g expected=%g\n", row, col,
                           static_cast<double>(out[row * width + col]), static_cast<double>(expected));
                }
                wrong++;
            }
        }
    }
    printf("%s n=%ld d=%ld vocab=%ld freq=%d mismatches=%zu\n", label, rows, width, weights, scale, wrong);
    aclDestroyTensor(g);
    aclDestroyTensor(i);
    aclDestroyTensor(o);
    if (workspace != nullptr)
        Require(aclrtFree(workspace), "workspace free");
    return wrong == 0;
}
int main()
{
    Require(aclInit(nullptr), "init");
    Require(aclrtSetDevice(0), "device");
    aclrtStream stream = nullptr;
    Require(aclrtCreateStream(&stream), "create stream");
    bool ok = true;
    // Invalid values must not alias legal rows after narrowing to int32.
    std::vector<int64_t> special{1,
                                 INT64_MIN,
                                 INT64_MAX,
                                 -(1LL << 32) + 1,
                                 -1,
                                 0,
                                 1,
                                 2,
                                 7,
                                 8,
                                 3000000000LL,
                                 (1LL << 32) + 1,
                                 (1LL << 32) + 2,
                                 INT32_MAX,
                                 1LL << 31,
                                 (1LL << 32) - 1};
    // Include vector-mask tails, tile tails, and multiple tiles on one core.
    for (int det : {0, 1}) {
        Require(aclrtSetSysParamOpt(ACL_OPT_DETERMINISTIC, det), "set deterministic");
        Require(aclrtCtxSetSysParamOpt(ACL_OPT_DETERMINISTIC, det), "set context deterministic");
        for (int64_t rows : {1, 5, 31, 32, 33, 63, 64, 65, 1024, 1025, 40961}) {
            std::vector<int64_t> ids(rows);
            for (int64_t j = 0; j < rows; ++j)
                ids[j] = special[j % special.size()];
            for (int64_t width : {8, 1024}) {
                for (bool scale : {false, true}) {
                    char name[128];
                    snprintf(name, sizeof(name), "i64 det%d n%ld d%ld freq%d", det, rows, width, scale);
                    ok &= Run(stream, name, width, 8, scale, 0, ids);
                }
            }
        }
    }
    Require(aclrtSetSysParamOpt(ACL_OPT_DETERMINISTIC, 0), "reset deterministic");
    Require(aclrtCtxSetSysParamOpt(ACL_OPT_DETERMINISTIC, 0), "reset context deterministic");
    // Exact index bits must survive even beyond the exact integer range of fp32.
    ok &= Run(stream, "exact int64 above 2^24", 1, 16777220, false, 0,
              {16777217, 16777218, (1LL << 32) + 16777217, (1LL << 32) + 2, 1});
    Require(aclrtDestroyStream(stream), "destroy stream");
    Require(aclrtResetDevice(0), "reset");
    Require(aclFinalize(), "finalize");
    return ok ? 0 : 1;
}
