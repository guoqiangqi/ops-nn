/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BASIC_TILING_HELPER_H
#define BASIC_TILING_HELPER_H

#include <cstdint>
// demo/pytorch/third_party/torchair/torchair/third_party/ascend/include/metadef/external/graph/types.h
#include "types.h"

struct BasicTiling {
    uint64_t singleCoreM = 1;
    uint64_t singleCoreN = 1;
    uint64_t singleCoreK = 1;
    uint64_t baseM = 1;
    uint64_t baseN = 1;
    uint64_t baseK = 1;
};

constexpr uint64_t BASIC_BLOCK_SIZE_64 = 64;
constexpr uint64_t BASIC_BLOCK_SIZE_128 = 128;
constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256;
constexpr uint64_t L0C_SIZE_256_KB = 256 * 1024;

inline BasicTiling CalcBasicTiling(uint64_t kSize, uint64_t l0cSize = L0C_SIZE_256_KB)
{
    BasicTiling tiling;

    tiling.baseM = (l0cSize == L0C_SIZE_256_KB) ? BASIC_BLOCK_SIZE_256 : BASIC_BLOCK_SIZE_128;
    tiling.baseN = BASIC_BLOCK_SIZE_256;
    tiling.baseK = BASIC_BLOCK_SIZE_64;

    tiling.singleCoreM = tiling.baseM;
    tiling.singleCoreN = tiling.baseN;
    tiling.singleCoreK = kSize;

    return tiling;
}

struct QuantBatchMatmulInfo {
public:
    uint64_t GetMatmulApiMSize() const;  // mm api单次计算的M
    uint64_t GetTotalMatmulApiMSize(uint64_t baseM) const;
    uint64_t GetTotalBaseMCnt(uint64_t baseM) const;
    void Reset();  // 新增数据成员要修改Reset函数

    bool initFlag = false;  // 避免重复解析flag
    bool transA = false;
    bool transB = false;
    bool hasBias = false;
    uint64_t mSize = 0UL;
    uint64_t mSizePerNpu = 0UL;
    uint64_t kSize = 0UL;
    uint64_t nSize = 0UL;
    uint64_t batchA = 0UL;
    uint64_t batchA1 = 0UL;
    uint64_t batchA2 = 0UL;
    uint64_t batchA3 = 0UL;
    uint64_t batchA4 = 0UL;
    uint64_t batchB = 0UL;
    uint64_t batchB1 = 0UL;
    uint64_t batchB2 = 0UL;
    uint64_t batchB3 = 0UL;
    uint64_t batchB4 = 0UL;
    uint64_t batchC = 0UL;
    uint64_t batchC1 = 0UL;
    uint64_t batchC2 = 0UL;
    uint64_t batchC3 = 0UL;
    uint64_t batchC4 = 0UL;
    uint64_t batchBias = 0UL;
    ge::DataType aDtype = ge::DT_INT8;
    ge::DataType bDtype = ge::DT_INT8;
    ge::DataType cDtype = ge::DT_FLOAT16;
    ge::DataType biasDtype = ge::DT_INT32;
    ge::DataType scaleDtype = ge::DT_UINT64;
    ge::DataType perTokenScaleDtype = ge::DT_FLOAT;
    ge::DataType x2TableDtype = ge::DT_INT4;
    bool isPerTensor = false;
    bool isPerChannel = false;
    bool isPertoken = false;
    bool isDoubleScale = false;
    bool isMxPerGroup = false;
    bool isPerBlock = false;
    bool isPerBlockPerToken = false;
    bool isLut = false;
    int64_t outDtype = 0L;
    uint32_t libApiWorkSpaceSize = 0U;
    uint64_t bf16ExtreWorkSpaceSize = 0UL;
    uint64_t groupSize = 0UL;
    uint64_t groupSizeM = 0UL;
    uint64_t groupSizeK = 0UL;
    uint64_t groupSizeN = 0UL;
    uint64_t x2TableKSize = 0UL;
    uint64_t x2TableNSize = 0UL;
    const char *opName = nullptr;
    ge::Format aFormat = ge::FORMAT_ND;
    ge::Format bFormat = ge::FORMAT_ND;
    ge::Format cFormat = ge::FORMAT_ND; // 新增数据成员要修改Reset函数
};

bool SetTilingData(QuantBatchMatmulV3TilingData& tilingData, QuantBatchMatmulInfo& inputParams_)
{
    // QuantBatchMatmulV3Params params;
    tilingData.params.batchA = 1;
    tilingData.params.batchB = 1;
    tilingData.params.batchC = 1;
    tilingData.params.singleCoreBatch = 1;
    tilingData.params.biasDtype = 3;
    // TCubeTiling matmulTiling;
    tilingData.matmulTiling.usedCoreNum = 1;
    tilingData.matmulTiling.M = inputParams_.mSize;
    tilingData.matmulTiling.N = inputParams_.nSize;
    tilingData.matmulTiling.Ka = inputParams_.kSize;
    tilingData.matmulTiling.Kb = inputParams_.kSize;
    auto tiling = CalcBasicTiling(inputParams_.kSize);
    tilingData.matmulTiling.singleCoreM = tiling.singleCoreM;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          
    tilingData.matmulTiling.singleCoreN = tiling.singleCoreN;                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          
    tilingData.matmulTiling.singleCoreK = tiling.singleCoreK;
    
    tilingData.matmulTiling.baseM = tiling.singleCoreM;
    tilingData.matmulTiling.baseN = tiling.singleCoreN;
    tilingData.matmulTiling.baseK = tiling.singleCoreK;
    
    tilingData.matmulTiling.depthA1 = 1;
    tilingData.matmulTiling.depthB1 = 1;
    tilingData.matmulTiling.stepM = 1;
    tilingData.matmulTiling.stepN = 1;
    tilingData.matmulTiling.isBias = 1;

    tilingData.matmulTiling.transLength = 2048;
    tilingData.matmulTiling.shareL1Size = 1664;
    tilingData.matmulTiling.shareL0CSize = 2048;
    tilingData.matmulTiling.batchM = 1;
    tilingData.matmulTiling.batchN = 1;

    tilingData.matmulTiling.singleBatchM = 1;
    tilingData.matmulTiling.singleBatchN = 1;
    tilingData.matmulTiling.stepKa = 1;
    tilingData.matmulTiling.stepKb = 1;
    tilingData.matmulTiling.dbL0A = 2;
    tilingData.matmulTiling.dbL0B = 2;
    tilingData.matmulTiling.dbL0C = 2;

    // L2cacheTileParam tileL2cacheTiling;
    // SlidingWindowParam adaptiveSlidingWin;

    return true;
}

#endif // BASIC_TILING_HELPER_H
