/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "kernel_operator.h"

// Expose the explicit-template Reg API calls in production headers to the C++17 CPU compiler.
using namespace AscendC::Reg;

struct AddLayerNormQuantRegbaseTilingData {
    int64_t rowsPerCore;
    int64_t rowsPerTailCore;
    int64_t rowsPerLoop;
    int64_t cols;
    int64_t colsPerLoop;
    int64_t colsLoopCount;
    int64_t colsTail;
    int64_t binaryAddNum;
    int64_t binaryAddK;
    int64_t binaryAddLastNum;
    float eps;
    uint32_t outputX;
};

struct AddLayerNormQuantEmptyTilingData {
    uint64_t usedCoreNum;
    uint64_t isDyn;
    uint64_t isDualQuant;
    uint64_t rows;
    uint64_t cols;
    uint64_t ubSize;
    uint64_t blockSize;
    uint64_t numBlocks;
    uint64_t lastBlockSize;
    uint64_t numBlocksLastCore;
    uint64_t sizeLastCore;
    uint64_t rowsPerCore;
    uint64_t rowsLastCore;
    uint64_t workspaceSize;
};

#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData;                                             \
    std::memcpy(&tilingData, tilingArg, sizeof(tilingStruct))
#define DTYPE_X1 float
#define DTYPE_SCALES1 float
#include "add_layer_norm_quant_apt.cpp"

#if !defined(__CCE_AICORE__)
#error "Zero-row tests must execute the Ascend 950 kernel entry"
#endif
namespace {
constexpr int32_t TARGET_AICORE_ARCH = 310;
static_assert(__CCE_AICORE__ == TARGET_AICORE_ARCH, "Zero-row tests must execute the Ascend 950 kernel entry");
} // namespace

TEST(AddLayerNormQuantEmptyRows950, DoesNotReadTilingOrWriteOutputs)
{
    constexpr size_t bufferSize = 64;
    constexpr uint8_t sentinel = 0x5A;
    auto* output = reinterpret_cast<uint8_t*>(AscendC::GmAlloc(bufferSize));
    ASSERT_NE(output, nullptr);
    std::memset(output, sentinel, bufferSize);
    ICPU_SET_TILING_KEY(0);
    ICPU_RUN_KF(add_layer_norm_quant, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, output, output, output, output, output, nullptr, nullptr);
    for (size_t i = 0; i < bufferSize; ++i) {
        EXPECT_EQ(output[i], sentinel);
    }
    AscendC::GmFree(output);
}
