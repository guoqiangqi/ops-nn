/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_index_put_dtype_matrix.cpp
 * \brief IndexPut kernel dtype matrix UT: 显式实例化 8 组 (self/value dtype × indices dtype)
 *        (INT8/FP16/BF16/FP32 × INT32/INT64), 覆盖 assign/accumulate/负索引/越界/多核切分。
 *        与 test_index_put.cpp(编译宏单组合)互补, 本文件不依赖 DTYPE_X/DTYPE_INDICES 宏。
 */
#include <cstdint>
#include <iostream>
#include <vector>

#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "data_utils.h"
#include "string.h"
#include "tikicpulib.h"
#endif

#include "../../../op_kernel/index_put_experimental_kernel.h"
#include "../../../op_kernel/index_put_tiling_data.h"

using namespace std;

namespace {

constexpr size_t kBlockBytes = 32;

size_t AlignUp(size_t size, size_t align) { return ((size + align - 1) / align) * align; }

template <typename U>
void CopyToGm(uint8_t* gm, const vector<U>& data)
{
    auto ptr = reinterpret_cast<U*>(gm);
    for (size_t i = 0; i < data.size(); ++i) {
        ptr[i] = data[i];
    }
}

// 生成 GM 上的 ListTensorDesc: [0] tensorPtr 数组字节偏移, [1..] 各索引张量地址, 末尾为实际索引数据
template <typename P>
uint8_t* BuildListTensorDesc(vector<uint8_t*>& gms, const vector<vector<P>>& idxVecs, size_t idxBytes)
{
    size_t listHeaderBytes = AlignUp((idxVecs.size() + 1) * sizeof(int64_t), kBlockBytes);
    size_t totalBytes = listHeaderBytes + idxBytes;
    uint8_t* list = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(totalBytes));
    gms.push_back(list);
    memset(list, 0, totalBytes);
    reinterpret_cast<int64_t*>(list)[0] = static_cast<int64_t>(sizeof(int64_t));
    uint8_t* dataPtr = list + listHeaderBytes;
    for (size_t j = 0; j < idxVecs.size(); ++j) {
        reinterpret_cast<int64_t*>(list)[1 + j] = reinterpret_cast<int64_t>(dataPtr);
        memcpy(dataPtr, idxVecs[j].data(), idxVecs[j].size() * sizeof(P));
        dataPtr += AlignUp(idxVecs[j].size() * sizeof(P), kBlockBytes);
    }
    return list;
}

// 通用 kernel 直调运行(模板化 T/P, 显式实例化各 dtype 组合)
template <typename T, typename P>
void RunKernel1D(size_t elemNum, const vector<P>& idx, const vector<T>& values, bool accumulate,
                 const vector<T>& expected, uint32_t blockDim = 1)
{
    size_t k = idx.size();
    size_t xByteSize = AlignUp(elemNum * sizeof(T), kBlockBytes);
    size_t valueByteSize = AlignUp(k * sizeof(T), kBlockBytes);
    size_t sizesByteSize = AlignUp(1 * sizeof(int64_t), kBlockBytes);
    size_t stridesByteSize = AlignUp(1 * sizeof(int64_t), kBlockBytes);
    size_t workspaceByteSize = 1024 * 1024;
    size_t tilingDataSize = sizeof(IndexPutTilingData);

    uint8_t* x = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(xByteSize));
    uint8_t* value = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(valueByteSize));
    vector<uint8_t*> gms;
    gms.push_back(x);
    gms.push_back(value);
    uint8_t* indices = BuildListTensorDesc<P>(gms, {idx}, AlignUp(k * sizeof(P), kBlockBytes));
    uint8_t* indexedSizes = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(sizesByteSize));
    uint8_t* indexedStrides = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(stridesByteSize));
    uint8_t* output = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(xByteSize));
    uint8_t* workspace = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(workspaceByteSize));
    uint8_t* tiling = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(tilingDataSize));
    gms.push_back(indexedSizes);
    gms.push_back(indexedStrides);
    gms.push_back(output);
    gms.push_back(workspace);
    gms.push_back(tiling);

    memset(x, 0, xByteSize);
    memset(value, 0, valueByteSize);
    memset(indexedSizes, 0, sizesByteSize);
    memset(indexedStrides, 0, stridesByteSize);
    memset(workspace, 0, workspaceByteSize);
    memset(tiling, 0, tilingDataSize);

    // self 初始数据: 0..elemNum-1 (小整数在 int8/fp16/bf16/fp32 均可精确表示)
    vector<T> selfData(elemNum);
    for (size_t i = 0; i < elemNum; ++i) {
        selfData[i] = static_cast<T>(static_cast<float>(i));
    }
    CopyToGm(x, selfData);
    CopyToGm(value, values);
    CopyToGm(output, selfData); // 输出 = self 副本(host 侧 clone 语义), kernel 只写索引位置
    CopyToGm(indexedSizes, vector<int64_t>{1});   // 标记第 0 维被索引
    CopyToGm(indexedStrides, vector<int64_t>{0}); // kernel 自行从 inputShape 反推 stride

    auto tilingData = reinterpret_cast<IndexPutTilingData*>(tiling);
    tilingData->inputLength = elemNum;
    tilingData->outputLength = k;
    tilingData->indexSize = k;
    tilingData->inputDimNum = 1;
    tilingData->indexedDimNum = 1;
    tilingData->indexedSizesNum = 1;
    tilingData->accumulateMode = accumulate ? 1 : 0;
    tilingData->inputShape[0] = elemNum;
    tilingData->coreNums = blockDim;
    tilingData->frontCoreNums = blockDim > 1 ? blockDim - 1 : 0;
    tilingData->frontCoreIndicesNums = blockDim > 1 ? k / blockDim : k;
    tilingData->tailCoreIndicesNums = blockDim > 1 ? k - (blockDim - 1) * (k / blockDim) : k;
    tilingData->sliceSize = 1;
    tilingData->sliceSizeAligned = 1;
    tilingData->tileLength = k;
    tilingData->tilingKey = 0;

    auto kernel = [accumulate](GM_ADDR inputX, GM_ADDR value, GM_ADDR indexedSizes, GM_ADDR indexedStrides,
                               GM_ADDR indices, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
        AscendC::SetSysWorkspace(workspace);
        auto td = reinterpret_cast<const IndexPutTilingData*>(tiling);
        if (accumulate) {
            IndexPut::KernelIndex<T, IndexPut::IndexPutAdd<T>, P> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, td, value);
            op.Process();
        } else {
            IndexPut::KernelIndex<T, IndexPut::IndexPutAssign<T>, P> op;
            op.Init(output, inputX, indexedSizes, indexedStrides, indices, td, value);
            op.Process();
        }
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, blockDim, x, value, indexedSizes, indexedStrides, indices, output, workspace, tiling);

    auto outData = reinterpret_cast<T*>(output);
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_FLOAT_EQ(static_cast<float>(outData[i]), static_cast<float>(expected[i])) << "mismatch at index " << i;
    }

    for (uint8_t* p : gms) {
        AscendC::GmFree(p);
    }
}

} // namespace

class IndexPutKernelDtypeTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "IndexPutKernelDtypeTest SetUp" << endl; }

    static void TearDownTestCase() { cout << "IndexPutKernelDtypeTest TearDown" << endl; }
};

// 每组合 5 个场景: assign / accumulate / 负索引转正 / 越界跳过 / 多核切分(blockDim=2)
#define INDEX_PUT_DTYPE_TESTS(TNAME, TTYPE, PTYPE)                                                                  \
    TEST_F(IndexPutKernelDtypeTest, assign_##TNAME)                                                                 \
    {                                                                                                               \
        RunKernel1D<TTYPE, PTYPE>(8, vector<PTYPE>{0, 3, 7}, vector<TTYPE>{10, 20, 30}, false,                      \
                                  vector<TTYPE>{10, 1, 2, 20, 4, 5, 6, 30});                                        \
    }                                                                                                               \
    TEST_F(IndexPutKernelDtypeTest, accumulate_##TNAME)                                                             \
    {                                                                                                               \
        RunKernel1D<TTYPE, PTYPE>(8, vector<PTYPE>{0, 3, 7}, vector<TTYPE>{10, 20, 30}, true,                       \
                                  vector<TTYPE>{10, 1, 2, 23, 4, 5, 6, 37});                                        \
    }                                                                                                               \
    TEST_F(IndexPutKernelDtypeTest, negative_index_##TNAME)                                                         \
    {                                                                                                               \
        RunKernel1D<TTYPE, PTYPE>(8, vector<PTYPE>{-1, -4}, vector<TTYPE>{100, -100}, false,                        \
                                  vector<TTYPE>{0, 1, 2, 3, -100, 5, 6, 100});                                      \
    }                                                                                                               \
    TEST_F(IndexPutKernelDtypeTest, out_of_range_##TNAME)                                                           \
    {                                                                                                               \
        RunKernel1D<TTYPE, PTYPE>(8, vector<PTYPE>{0, 8, -9, 2}, vector<TTYPE>{10, 20, 30, 40}, false,              \
                                  vector<TTYPE>{10, 1, 40, 3, 4, 5, 6, 7});                                         \
    }                                                                                                               \
    TEST_F(IndexPutKernelDtypeTest, multi_core_split_##TNAME)                                                       \
    {                                                                                                               \
        RunKernel1D<TTYPE, PTYPE>(8, vector<PTYPE>{0, 1, 2, 3, 4, 5}, vector<TTYPE>{10, 20, 30, 40, 50, 60}, false, \
                                  vector<TTYPE>{10, 20, 30, 40, 50, 60, 6, 7}, 2);                                  \
    }

// INT8 × INT32/INT64
INDEX_PUT_DTYPE_TESTS(int8_i32, int8_t, int32_t)
INDEX_PUT_DTYPE_TESTS(int8_i64, int8_t, int64_t)
// FP16 × INT32/INT64
INDEX_PUT_DTYPE_TESTS(fp16_i32, half, int32_t)
INDEX_PUT_DTYPE_TESTS(fp16_i64, half, int64_t)
// BF16 × INT32/INT64
INDEX_PUT_DTYPE_TESTS(bf16_i32, bfloat16_t, int32_t)
INDEX_PUT_DTYPE_TESTS(bf16_i64, bfloat16_t, int64_t)
// FP32 × INT32/INT64
INDEX_PUT_DTYPE_TESTS(fp32_i32, float, int32_t)
INDEX_PUT_DTYPE_TESTS(fp32_i64, float, int64_t)
