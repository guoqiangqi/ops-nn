/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_index_check.cpp
 * \brief IndexCheck kernel direct-invoke UT (910b)
 *        IndexCheck 无输出：kernel 仅校验 indices 是否落在 bounds 内，越界由 ascendc_assert 触发。
 *        故 UT 以"合法输入下各分支可正常跑完、不触发断言"为判定，覆盖：
 *        scalar 路径(< 一个 block)、batch 循环路径、多核切分、多张量、负索引按 bound 归一化。
 *        编译宏 DTYPE_INDICES_LIST 由 tests/ut/op_kernel/CMakeLists.txt 注入。
 */
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "index_check_experimental_tiling_def.h"

using namespace std;

using P = DTYPE_INDICES_LIST;

extern "C" __global__ __aicore__ void index_check(GM_ADDR bounds, GM_ADDR indexList, GM_ADDR workSpace, GM_ADDR tiling);

namespace {
constexpr size_t kBlockBytes = 32;
constexpr size_t kWorkspaceBytes = 16 * 1024 * 1024 + 512;

size_t AlignUp(size_t size, size_t align) { return ((size + align - 1) / align) * align; }

// 生成 GM 上的 ListTensorDesc: [0]=张量指针数组字节偏移, [1..]=各张量地址, 之后为索引数据。
// 布局与 kernel 内 GetTensorAddr 的解析方式保持一致。
uint8_t* BuildListTensorDesc(vector<uint8_t*>& gms, const vector<vector<P>>& idxVecs)
{
    size_t listHeaderBytes = AlignUp((idxVecs.size() + 1) * sizeof(int64_t), kBlockBytes);
    size_t idxBytes = 0;
    for (const auto& v : idxVecs) {
        idxBytes += AlignUp(v.size() * sizeof(P), kBlockBytes);
    }
    uint8_t* list = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(listHeaderBytes + idxBytes));
    gms.push_back(list);
    memset(list, 0, listHeaderBytes + idxBytes);
    reinterpret_cast<int64_t*>(list)[0] = static_cast<int64_t>(sizeof(int64_t));
    uint8_t* dataPtr = list + listHeaderBytes;
    for (size_t j = 0; j < idxVecs.size(); ++j) {
        reinterpret_cast<int64_t*>(list)[1 + j] = reinterpret_cast<int64_t>(dataPtr);
        memcpy(dataPtr, idxVecs[j].data(), idxVecs[j].size() * sizeof(P));
        dataPtr += AlignUp(idxVecs[j].size() * sizeof(P), kBlockBytes);
    }
    return list;
}

// 运行一次 index_check。所有索引都必须合法(bounds 内, 负值按 +bound 归一化), 否则 kernel 内断言失败。
void RunIndexCheck(const vector<int64_t>& bounds, const vector<vector<P>>& idxVecs, uint64_t maxBatchSize,
                   uint32_t blockDim)
{
    size_t boundsBytes = AlignUp(bounds.size() * sizeof(int64_t), kBlockBytes);
    size_t tilingDataSize = AlignUp(sizeof(IndexCheckTilingData), kBlockBytes);

    vector<uint8_t*> gms;
    uint8_t* boundsGm = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(boundsBytes));
    uint8_t* indexList = BuildListTensorDesc(gms, idxVecs);
    uint8_t* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(kWorkspaceBytes));
    uint8_t* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(tilingDataSize));
    gms.push_back(boundsGm);
    gms.push_back(workspace);
    gms.push_back(tiling);

    memset(boundsGm, 0, boundsBytes);
    memset(workspace, 0, kWorkspaceBytes);
    memset(tiling, 0, tilingDataSize);
    for (size_t i = 0; i < bounds.size(); ++i) {
        reinterpret_cast<int64_t*>(boundsGm)[i] = bounds[i];
    }

    auto tilingData = reinterpret_cast<IndexCheckTilingData*>(tiling);
    tilingData->params.usedCoreNum = blockDim;
    tilingData->params.tensorId = idxVecs.size();
    tilingData->params.maxBatchSize = maxBatchSize;
    for (size_t i = 0; i < idxVecs.size(); ++i) {
        tilingData->params.tensorLens[i] = idxVecs[i].size();
    }

    auto kernel = [](GM_ADDR b, GM_ADDR il, GM_ADDR ws, GM_ADDR t) { ::index_check(b, il, ws, t); };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, blockDim, boundsGm, indexList, workspace, tiling);

    ASSERT_TRUE(true);
    for (uint8_t* p : gms) {
        AscendC::GmFree(p);
    }
}
} // namespace

class IndexCheckKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "IndexCheckKernelTest SetUp" << endl; }
    static void TearDownTestCase() { cout << "IndexCheckKernelTest TearDown" << endl; }
};

// 单张量、单核、scalar 路径(len < 一个 block 的元素数)
TEST_F(IndexCheckKernelTest, index_check_scalar_path) { RunIndexCheck({10}, {{0, 3, 7, 9}}, 64, 1); }

// 单张量、单核、batch 循环路径(len > maxBatchSize, 走 ProcessBatch 多次)
TEST_F(IndexCheckKernelTest, index_check_batch_loop)
{
    vector<P> idx(100);
    for (size_t i = 0; i < idx.size(); ++i) {
        idx[i] = static_cast<P>(i % 100);
    }
    RunIndexCheck({100}, {idx}, 16, 1);
}

// 多核切分(blockDim > 1): 每核处理一段, 覆盖 frontCore/tailCore 分支
TEST_F(IndexCheckKernelTest, index_check_multicore)
{
    vector<P> idx(101);
    for (size_t i = 0; i < idx.size(); ++i) {
        idx[i] = static_cast<P>(i);
    }
    RunIndexCheck({101}, {idx}, 64, 4);
}

// 多张量: 不同长度/不同 bounds, len 非核数整除(每核区间不均)
TEST_F(IndexCheckKernelTest, index_check_multi_tensor)
{
    vector<P> idx0{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    vector<P> idx1{0, 9, 4, 5};
    RunIndexCheck({10, 10}, {idx0, idx1}, 8, 3);
}

// 负索引按 bounds 归一化(-1 -> bound-1), 覆盖 kernel 内 idx<0 分支
TEST_F(IndexCheckKernelTest, index_check_negative_index) { RunIndexCheck({10}, {{-1, -10, 0}}, 4, 1); }

// 单元素张量(tensorLen == 1)
TEST_F(IndexCheckKernelTest, index_check_single_element) { RunIndexCheck({1}, {{0}}, 4, 1); }
