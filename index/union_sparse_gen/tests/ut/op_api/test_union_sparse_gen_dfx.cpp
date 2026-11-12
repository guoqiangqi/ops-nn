/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdlib>
#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include <aclnn/opdev/op_errno.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#include "aclnn_union_sparse_gen.h"

struct Arguments {
    std::array<aclTensor*, 9> tensors{};
    int64_t x = 1, y = 128, w = 8, maxq = -1, maxkv = -1, layout = 4, residual = 0, groups = 1, logical = 256;
    int64_t mask = 1;
    bool sorted = true;
    bool nullShape = false;
    size_t shapeSize = 2;
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
};

static const std::array<std::vector<int64_t>, 9> kShapes = {
    std::vector<int64_t>{1, 8, 16}, {1, 8}, {2}, {2}, {1}, {1}, {1, 1, 128}, {1, 1}, {1, 1, 16384}};

static aclTensor* Tensor(std::vector<int64_t> dims, aclDataType dtype = ACL_INT32, aclFormat format = ACL_FORMAT_ND)
{
    std::vector<int64_t> strides(dims.size(), 1);
    for (size_t i = dims.size(); i > 1; --i)
        strides[i - 2] = strides[i - 1] * dims[i - 1];
    return aclCreateTensor(dims.data(), dims.size(), dtype, strides.data(), 0, format, dims.data(), dims.size(),
                           nullptr);
}

static Arguments Defaults()
{
    Arguments a;
    for (size_t i = 0; i < kShapes.size(); ++i) {
        a.tensors[i] = Tensor(kShapes[i]);
    }
    for (auto* t : a.tensors)
        if (!t)
            std::abort();
    return a;
}

int main(int argc, char** argv)
{
    if (aclInit(nullptr) != ACL_SUCCESS)
        return 2;
    if (argc > 1 && aclrtSetDevice(std::atoi(argv[1])) != ACL_SUCCESS)
        return 2;
    int passed = 0;
    auto run = [&](const char* name, const char* expectedText, int expectedCode,
                   const std::function<void(Arguments&)>& mutate, int nullResult = 0, const char* detail = "") {
        auto a = Defaults();
        auto original = a.tensors;
        mutate(a);
        (void)aclGetRecentErrMsg();
        const int64_t shapeData[] = {a.x, a.y, 1};
        auto* blockShape = a.nullShape ? nullptr : aclCreateIntArray(shapeData, a.shapeSize);
        const int status = aclnnUnionSparseGenGetWorkspaceSize(
            a.tensors[0], a.tensors[1], a.tensors[2], a.tensors[3], a.tensors[4], a.tensors[5], blockShape, a.w, a.mask,
            a.maxq, a.maxkv, a.layout, a.sorted, a.residual, a.groups, a.logical, a.tensors[6], a.tensors[7],
            a.tensors[8], nullResult == 1 ? nullptr : &a.bytes, nullResult == 2 ? nullptr : &a.executor);
        if (blockShape != nullptr) {
            aclDestroyIntArray(blockShape);
        }
        const char* text = aclGetRecentErrMsg();
        const std::string message = text ? text : "";
        const bool okay = status == expectedCode && message.find(expectedText) != std::string::npos &&
                          message.find(detail) != std::string::npos;
        std::printf("%s status=%d message=%s %s\n", name, status, message.c_str(), okay ? "PASS" : "FAIL");
        for (size_t i = 0; i < a.tensors.size(); ++i)
            if (a.tensors[i] && a.tensors[i] != original[i])
                aclDestroyTensor(a.tensors[i]);
        for (auto* t : original)
            aclDestroyTensor(t);
        if (!okay)
            std::exit(1);
        ++passed;
    };
    const char* names[] = {"sparseBlockIdx", "sparseBlockCount", "cuSqlenQ",         "cuSqlenKv", "seqUsedQ",
                           "seqUsedKv",      "unionSparseIdx",   "unionSparseCount", "exactMask"};
    for (int i : {0, 1, 6, 7, 8})
        run(names[i], names[i], ACLNN_ERR_PARAM_NULLPTR, [=](Arguments& a) { a.tensors[i] = nullptr; });
    run("missingFixedQ", "cuSqlenQ,seqUsedQ,seqUsedKv", ACLNN_ERR_PARAM_INVALID,
        [](Arguments& a) { a.tensors[2] = a.tensors[4] = nullptr; });
    run("missingFixedKV", "cuSqlenQ,seqUsedQ,seqUsedKv", ACLNN_ERR_PARAM_INVALID,
        [](Arguments& a) { a.tensors[2] = a.tensors[5] = nullptr; });
    run("fixedValidLengths", "layoutSparsePattern", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) {
        a.tensors[2] = nullptr;
        a.maxq = a.maxkv = -2;
        a.layout = 0;
    });
    run("nullBlockShape", "blockShape", ACLNN_ERR_PARAM_NULLPTR, [](Arguments& a) { a.nullShape = true; });
    for (size_t size : {0, 1, 3}) {
        run("blockShapeLength", "blockShape", ACLNN_ERR_PARAM_INVALID, [=](Arguments& a) { a.shapeSize = size; });
    }
    run("maskType2", "maskType", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) { a.mask = 2; });
    run("workspaceSize", "workspaceSize", ACLNN_ERR_PARAM_NULLPTR, [](Arguments&) {}, 1);
    run("executor", "executor", ACLNN_ERR_PARAM_NULLPTR, [](Arguments&) {}, 2);
    run("missingKV", "cuSqlenKv,seqUsedKv", ACLNN_ERR_PARAM_INVALID,
        [](Arguments& a) { a.tensors[3] = a.tensors[5] = nullptr; });
    for (int i = 0; i < 9; ++i) {
        run(
            "dtype", names[i], ACLNN_ERR_PARAM_INVALID,
            [=](Arguments& a) { a.tensors[i] = Tensor(kShapes[i], ACL_FLOAT); }, 0, "EZ0019");
        run(
            "rank", names[i], ACLNN_ERR_PARAM_INVALID, [=](Arguments& a) { a.tensors[i] = Tensor({1, 1, 1, 1}); }, 0,
            "EZ0011");
        run(
            "format", names[i], ACLNN_ERR_PARAM_INVALID,
            [=](Arguments& a) { a.tensors[i] = Tensor(kShapes[i], ACL_INT32, ACL_FORMAT_FRACTAL_NZ); }, 0, "EZ0017");
    }
    for (int64_t y : {4, 8, 16})
        run("unsupportedY", "blockShape", ACLNN_ERR_PARAM_INVALID, [=](Arguments& a) { a.y = y; });
    for (int64_t w : {16, 32})
        run("unsupportedW", "unionSize", ACLNN_ERR_PARAM_INVALID, [=](Arguments& a) { a.w = w; });
    run("unsorted", "isInputIdxSorted", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) { a.sorted = false; });
    run("tailMode", "residualBlockMode", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) { a.residual = 1; });
    run("blockX", "blockShape", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) { a.x = 2; });
    run("blockY", "blockShape", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) { a.y = 3; });
    run("unionSize", "unionSize", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) { a.w = 4; });
    run("maskType", "maskType", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) { a.mask = 3; });
    run("ignoredMaxQ", "layoutSparsePattern", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) {
        a.maxq = -2;
        a.layout = 0;
    });
    run("ignoredMaxKv", "layoutSparsePattern", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) {
        a.maxkv = -2;
        a.layout = 0;
    });
    run("layoutSparsePattern", "layoutSparsePattern", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) { a.layout = 0; });
    run("residualBlockMode", "residualBlockMode", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) { a.residual = 2; });
    run("totalqUnionNum", "totalqUnionNum", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) { a.groups = -1; });
    run("maxLogicalBlocks", "maxLogicalBlocks", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) { a.logical = 0; });
    run("K", "K", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) { a.tensors[0] = Tensor({1, 8, 0}); });
    run("prefixEmpty", "cuSqlenQ", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) { a.tensors[2] = Tensor({0}); });
    for (int i : {1, 3, 4, 5, 6, 7, 8})
        run("shape", names[i], ACLNN_ERR_PARAM_INVALID, [=](Arguments& a) {
            std::vector<int64_t> shape = i == 1 ? std::vector<int64_t>{2, 8} :
                                         i == 6 ? std::vector<int64_t>{2, 1, 128} :
                                         i == 7 ? std::vector<int64_t>{2, 1} :
                                         i == 8 ? std::vector<int64_t>{2, 1, 512} :
                                                  std::vector<int64_t>{3};
            a.tensors[i] = Tensor(shape);
        });
    run("outputOverflow", "output geometry", ACLNN_ERR_PARAM_INVALID, [](Arguments& a) { a.groups = INT64_MAX; });
    std::printf("DFX_NEGATIVE_PASS cases=%d\n", passed);
    aclFinalize();
    return 0;
}
