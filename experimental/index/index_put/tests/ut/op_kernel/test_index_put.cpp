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
 * \file test_index_put.cpp
 * \brief IndexPut kernel direct-invoke UT (单算子, 910b)
 *        数据流: indexed_sizes/indexed_strides + indices -> kernel 内合一 -> 散射写回。
 *        编译宏: DTYPE_X(self/value 类型) / DTYPE_INDICES(索引类型), 由 op_kernel/CMakeLists.txt 注入,
 *        同一测试代码在多个 dtype 组合下编译运行(覆盖 INT8/FP16/BF16/FP32 × INT32/INT64)。
 *        用例覆盖: assign / accumulate、1D/2D(行索引 sliceSize>1)、multi 索引、负索引转正、越界跳过、多核切分。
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

#include "../../../op_kernel/index_put.cpp"
#include "../../../op_kernel/index_put_tiling_data.h"

using namespace std;

namespace {
constexpr size_t kBlockBytes = 32;

size_t AlignUp(size_t size, size_t align) { return ((size + align - 1) / align) * align; }

using T = DTYPE_X;         // self/value 元素类型(编译宏注入)
using P = DTYPE_INDICES;   // 索引元素类型(编译宏注入)

template <typename U>
void CopyToGm(uint8_t* gm, const vector<U>& data)
{
    auto ptr = reinterpret_cast<U*>(gm);
    for (size_t i = 0; i < data.size(); ++i) {
        ptr[i] = data[i];
    }
}

// 生成 GM 上的 ListTensorDesc: [0] tensorPtr 数组字节偏移, [1..] 各索引张量地址, 末尾为实际索引数据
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

// 通用 kernel 直调运行: self[K 个索引点] 散射写回
// 1D: elemNum 元素, k 个索引点, sliceSize=1; 2D 行索引: sliceSize>1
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
    uint8_t* indices = nullptr;
    vector<uint8_t*> gms;
    gms.push_back(x);
    gms.push_back(value);
    size_t idxByteSize = 0;
    indices = BuildListTensorDesc(gms, {idx}, AlignUp(k * sizeof(P), kBlockBytes));
    idxByteSize = AlignUp(2 * sizeof(int64_t), kBlockBytes) + AlignUp(k * sizeof(P), kBlockBytes);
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

    // self 初始数据: 0..elemNum-1 (fp16/bf16 用整数值精确表示)
    vector<T> selfData(elemNum);
    for (size_t i = 0; i < elemNum; ++i) {
        selfData[i] = static_cast<T>(static_cast<float>(i));
    }
    CopyToGm(x, selfData);
    CopyToGm(value, values);
    CopyToGm(output, selfData);  // 输出 = self 副本(host 侧 clone 语义), kernel 只写索引位置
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
    if (blockDim > 1) {
        tilingData->coreNums = blockDim;
        tilingData->frontCoreNums = blockDim - 1;
        uint64_t perCore = k / blockDim;
        tilingData->frontCoreIndicesNums = perCore;
        tilingData->tailCoreIndicesNums = k - (blockDim - 1) * perCore;
    } else {
        tilingData->coreNums = 1;
        tilingData->frontCoreNums = 0;
        tilingData->frontCoreIndicesNums = k;
        tilingData->tailCoreIndicesNums = k;
    }
    tilingData->sliceSize = 1;
    tilingData->sliceSizeAligned = 1;
    tilingData->tileLength = k;
    tilingData->tilingKey = 0;

    auto kernel = [](GM_ADDR inputX, GM_ADDR value, GM_ADDR indexedSizes, GM_ADDR indexedStrides,
                     GM_ADDR indices, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
        ::index_put<0>(inputX, value, indexedSizes, indexedStrides, indices, output, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, blockDim, x, value, indexedSizes, indexedStrides, indices, output, workspace, tiling);

    auto outData = reinterpret_cast<T*>(output);
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_FLOAT_EQ(static_cast<float>(outData[i]), static_cast<float>(expected[i]))
            << "mismatch at index " << i;
    }

    for (uint8_t* p : gms) {
        AscendC::GmFree(p);
    }
    (void)idxByteSize;
}
} // namespace

class IndexPutKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "IndexPutKernelTest SetUp" << endl; }

    static void TearDownTestCase() { cout << "IndexPutKernelTest TearDown" << endl; }
};

// assign: self[0]=10, self[3]=20, self[7]=30, 其余保持原值
TEST_F(IndexPutKernelTest, index_put_assign_smoke)
{
    const vector<P> idx{0, 3, 7};
    const vector<T> values{10, 20, 30};
    const vector<T> expected{10, 1, 2, 20, 4, 5, 6, 30};
    RunKernel1D(8, idx, values, false, expected);
}

// accumulate: self[0] += 10, self[3] += 20, self[7] += 30
TEST_F(IndexPutKernelTest, index_put_accumulate)
{
    const vector<P> idx{0, 3, 7};
    const vector<T> values{10, 20, 30};
    const vector<T> expected{10, 1, 2, 23, 4, 5, 6, 37};
    RunKernel1D(8, idx, values, true, expected);
}

// 负索引转正: self[-1] = self[7], self[-4] = self[4]
TEST_F(IndexPutKernelTest, index_put_negative_index)
{
    const vector<P> idx{-1, -4};
    const vector<T> values{100, 200};
    const vector<T> expected{0, 1, 2, 3, 200, 5, 6, 100};
    RunKernel1D(8, idx, values, false, expected);
}

// 越界索引跳过(与 torch 语义一致): self[8], self[-9] 越界, 不写
TEST_F(IndexPutKernelTest, index_put_out_of_range_skip)
{
    const vector<P> idx{0, 8, -9, 2};
    const vector<T> values{10, 20, 30, 40};
    const vector<T> expected{10, 1, 40, 3, 4, 5, 6, 7};
    RunKernel1D(8, idx, values, false, expected);
}

// 多核切分(blockDim=2): K=6 均分两核, 各核 3 个索引点
TEST_F(IndexPutKernelTest, index_put_multi_core_split)
{
    const vector<P> idx{0, 1, 2, 3, 4, 5};
    const vector<T> values{10, 20, 30, 40, 50, 60};
    const vector<T> expected{10, 20, 30, 40, 50, 60, 6, 7};
    RunKernel1D(8, idx, values, false, expected, 2);
}

// 多核切分封顶回归(红线2/4): K=5, blockDim=4, 旧 ceil 数学 (4-1)*ceil(5/4)=6 > 5 会下溢,
// 整除切分 (blockId*K/cores) 必须精确覆盖 [0,5) 不越界不重不漏
TEST_F(IndexPutKernelTest, index_put_multi_core_split_cap)
{
    const vector<P> idx{0, 1, 2, 3, 4};
    const vector<T> values{10, 20, 30, 40, 50};
    const vector<T> expected{10, 20, 30, 40, 50, 5, 6, 7};
    RunKernel1D(8, idx, values, false, expected, 4);
}

// 2D 行索引(sliceSize>1)通用运行: self[idx 行] 整行替换
void RunKernel2D(size_t rows, size_t cols, const vector<P>& idx, const vector<T>& values,
                 const vector<T>& expected)
{
    size_t xByteSize = AlignUp(rows * cols * sizeof(T), kBlockBytes);
    size_t valueByteSize = AlignUp(idx.size() * cols * sizeof(T), kBlockBytes);
    size_t sizesByteSize = AlignUp(1 * sizeof(int64_t), kBlockBytes);
    size_t stridesByteSize = AlignUp(1 * sizeof(int64_t), kBlockBytes);
    size_t workspaceByteSize = 1024 * 1024;
    size_t tilingDataSize = sizeof(IndexPutTilingData);

    uint8_t* x = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(xByteSize));
    uint8_t* value = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(valueByteSize));
    vector<uint8_t*> gms;
    gms.push_back(x);
    gms.push_back(value);
    uint8_t* indices = BuildListTensorDesc(gms, {idx}, AlignUp(idx.size() * sizeof(P), kBlockBytes));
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

    vector<T> selfData(rows * cols);
    for (size_t i = 0; i < rows * cols; ++i) {
        selfData[i] = static_cast<T>(static_cast<float>(i));
    }
    CopyToGm(x, selfData);
    CopyToGm(value, values);
    CopyToGm(output, selfData);
    CopyToGm(indexedSizes, vector<int64_t>{1});
    CopyToGm(indexedStrides, vector<int64_t>{0});

    auto tilingData = reinterpret_cast<IndexPutTilingData*>(tiling);
    tilingData->inputLength = rows * cols;
    tilingData->outputLength = idx.size() * cols;
    tilingData->indexSize = idx.size();
    tilingData->inputDimNum = 2;
    tilingData->indexedDimNum = 1;
    tilingData->indexedSizesNum = 1;
    tilingData->accumulateMode = 0;
    tilingData->inputShape[0] = rows;
    tilingData->inputShape[1] = cols;
    tilingData->coreNums = 1;
    tilingData->frontCoreNums = 0;
    tilingData->frontCoreIndicesNums = idx.size();
    tilingData->tailCoreIndicesNums = idx.size();
    tilingData->sliceSize = cols;
    tilingData->sliceSizeAligned = cols;
    tilingData->tileLength = idx.size();
    tilingData->tilingKey = 0;

    auto kernel = [](GM_ADDR inputX, GM_ADDR value, GM_ADDR indexedSizes, GM_ADDR indexedStrides,
                     GM_ADDR indices, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
        ::index_put<0>(inputX, value, indexedSizes, indexedStrides, indices, output, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(kernel, 1, x, value, indexedSizes, indexedStrides, indices, output, workspace, tiling);

    auto outData = reinterpret_cast<T*>(output);
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_FLOAT_EQ(static_cast<float>(outData[i]), static_cast<float>(expected[i]))
            << "mismatch at index " << i;
    }

    for (uint8_t* p : gms) {
        AscendC::GmFree(p);
    }
}

// 2D 行索引(sliceSize>1): self[i0:j0] 整行替换
TEST_F(IndexPutKernelTest, index_put_2d_row_assign)
{
    constexpr size_t rows = 4;
    constexpr size_t cols = 4;
    const vector<P> idx{1, 3};
    // values: [2, cols] 两行
    vector<T> values{100, 101, 102, 103, 300, 301, 302, 303};
    // expected: self[1] 与 self[3] 整行替换, 其余行保持 0..15
    vector<T> expected(rows * cols);
    for (size_t i = 0; i < rows * cols; ++i) {
        expected[i] = static_cast<T>(static_cast<float>(i));
    }
    for (size_t c = 0; c < cols; ++c) {
        expected[1 * cols + c] = values[c];
        expected[3 * cols + c] = values[cols + c];
    }
    RunKernel2D(rows, cols, idx, values, expected);
}

// 2D 行索引 chunk 分块回归(3.2): sliceSize=32768(fp32 行 128KB > UB 单缓冲预算 ~98KB)
// -> kernel 按 chunk 切分(chunksPerRow_>1)处理大行, 保证 UB 不超配
TEST_F(IndexPutKernelTest, index_put_2d_row_assign_chunk)
{
    constexpr size_t rows = 4;
    constexpr size_t cols = 32768;
    const vector<P> idx{1, 3};
    vector<T> values(idx.size() * cols);
    for (size_t r = 0; r < idx.size(); ++r) {
        for (size_t c = 0; c < cols; ++c) {
            values[r * cols + c] = static_cast<T>(static_cast<float>(1000 + r * 100 + c % 17));
        }
    }
    vector<T> expected(rows * cols);
    for (size_t i = 0; i < rows * cols; ++i) {
        expected[i] = static_cast<T>(static_cast<float>(i));
    }
    for (size_t r = 0; r < idx.size(); ++r) {
        for (size_t c = 0; c < cols; ++c) {
            expected[idx[r] * cols + c] = values[r * cols + c];
        }
    }
    RunKernel2D(rows, cols, idx, values, expected);
}
