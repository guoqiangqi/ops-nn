/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mat_mul_sc_splitk_al1_fullload_block.h
 * \brief Single core split K with AL1 full load block parameter management
 */
#ifndef __OP_KERNEL_MATMUL_V3_SC_SPLITK_AL1_FULLLOAD_BLOCK_H__
#define __OP_KERNEL_MATMUL_V3_SC_SPLITK_AL1_FULLLOAD_BLOCK_H__

#include "mat_mul_v3_common.h"
#include "kernel_operator.h"
#include "mat_mul_base_block.h"

using namespace AscendC;
using namespace matmul;

struct SingleCoreSplitKAL1FullLoadBlockArgs {
    bool isTransposeA;
    bool isTransposeB;
    uint32_t isHf32;

    uint64_t nCnt;
    uint64_t kCnt;
    uint64_t nCoreTail;
    uint64_t kCoreTail;
    uint64_t loopK;

    uint64_t innerBlockN;
    uint64_t innerLoopN;
    bool atomicAddFlag;

    uint64_t index;
    uint64_t totalCnt;
    uint64_t round;
    uint64_t realRound;
    uint64_t preCoreNum;

    uint64_t nCoreUse;
    uint64_t kCoreUse;
    uint64_t mCoreUse;

    uint64_t nIndex;

    uint64_t outNAlign;
    uint64_t c0Size;
    uint64_t alignedOriM;
    uint64_t alignedOriN;
    uint64_t alignedKaSize;
    uint64_t alignedKbSize;

    uint64_t kAL1FullLoadSize;
    uint64_t kAL1FullLoadDepth;
    uint64_t currentKBlockStart;
    uint64_t currentKBlockSize;

    uint64_t coreOffsetN;
    uint64_t coreIdx;
};

class MatmulSingleCoreSplitKAL1FullLoadBlock {
public:
    __aicore__ inline MatmulSingleCoreSplitKAL1FullLoadBlock() {}
    template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE>
    __aicore__ inline void Init(const MatmulTilingData *matmulTilingData);
    __aicore__ inline void UpdateBlockCnt();
    __aicore__ inline void InitBlockIndex();
    __aicore__ inline void UpdateBlockParamsN(uint64_t innerNIndex);
    __aicore__ inline void UpdateBlockParamsK(uint64_t kIndex);
    __aicore__ inline void UpdateBlockIndex();
    template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE>
    __aicore__ inline void CalcGMOffset(uint64_t kIndex, uint64_t innerNIndex);
    template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE>
    __aicore__ inline void CalcAL1Offset(uint64_t kIndex);

public:
    BlockOffset offset_;
    SingleCoreSplitKAL1FullLoadBlockArgs params_;
    const MatmulTilingData *matmulTilingData_;
};

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE>
__aicore__ inline void MatmulSingleCoreSplitKAL1FullLoadBlock::Init(
    const MatmulTilingData *matmulTilingData)
{
    matmulTilingData_ = matmulTilingData;
    params_.isTransposeA = matmulTilingData_->matmulRunInfo.transA;
    params_.isTransposeB = matmulTilingData_->matmulRunInfo.transB;
    params_.isHf32 = matmulTilingData_->matmulRunInfo.isHf32;

    params_.mCoreUse = static_cast<uint64_t>(matmulTilingData_->matmulTiling.M);
    params_.nCnt = MMV3DivCeil(matmulTilingData_->matmulTiling.N,
                               matmulTilingData_->matmulTiling.singleCoreN);
    params_.kCnt = MMV3DivCeil(matmulTilingData_->matmulTiling.Ka,
                               matmulTilingData_->matmulTiling.singleCoreK);
    params_.nCoreTail = static_cast<uint64_t>(matmulTilingData_->matmulTiling.N) -
                        (params_.nCnt - 1) * matmulTilingData_->matmulTiling.singleCoreN;
    params_.kCoreTail = static_cast<uint64_t>(matmulTilingData_->matmulTiling.Ka) -
                        (params_.kCnt - 1) * matmulTilingData_->matmulTiling.singleCoreK;
    params_.loopK = params_.kCnt;
    params_.innerBlockN = static_cast<uint64_t>(matmulTilingData_->matmulTiling.stepN) *
                          matmulTilingData_->matmulTiling.baseN;
    params_.atomicAddFlag = false;
    params_.index = 0;
    params_.totalCnt = params_.nCnt;
    params_.round = MMV3DivCeil(params_.totalCnt, matmulTilingData_->matmulTiling.usedCoreNum);
    params_.realRound = 0;
    params_.preCoreNum = params_.totalCnt % matmulTilingData_->matmulTiling.usedCoreNum;
    if (params_.preCoreNum == 0) {
        params_.preCoreNum = matmulTilingData_->matmulTiling.usedCoreNum;
    }
    params_.nCoreUse = matmulTilingData_->matmulTiling.singleCoreN;
    params_.kCoreUse = matmulTilingData_->matmulTiling.singleCoreK;
    params_.coreIdx = GetCurrentBlockIdx();

    uint64_t cTypeSize = 64;
    params_.outNAlign = MMV3DivCeil(matmulTilingData_->matmulTiling.N, cTypeSize) * cTypeSize;
    using A_T = typename A_TYPE::T;
    if constexpr (sizeof(A_T) == sizeof(float)) {
        params_.outNAlign = matmulTilingData_->matmulTiling.N;
    }

    GetSizeC0<A_T>(params_.c0Size);
    params_.alignedOriM = MMV3DivCeil(matmulTilingData_->matmulTiling.M, ALIGNED_H) * ALIGNED_H;
    params_.alignedOriN = MMV3DivCeil(matmulTilingData_->matmulTiling.N, params_.c0Size) * params_.c0Size;
    params_.alignedKaSize = MMV3DivCeil(matmulTilingData_->matmulTiling.Ka, params_.c0Size) * params_.c0Size;
    params_.alignedKbSize = MMV3DivCeil(matmulTilingData_->matmulTiling.Kb, ALIGNED_H) * ALIGNED_H;

    params_.kAL1FullLoadSize = static_cast<uint64_t>(matmulTilingData_->matmulTiling.singleCoreK);
    params_.kAL1FullLoadDepth = static_cast<uint64_t>(matmulTilingData_->matmulTiling.depthA1);
    params_.currentKBlockStart = 0;
    params_.currentKBlockSize = params_.kAL1FullLoadSize;
}

__aicore__ inline void MatmulSingleCoreSplitKAL1FullLoadBlock::InitBlockIndex()
{
    if (params_.coreIdx < params_.preCoreNum) {
        params_.index = params_.coreIdx * params_.round;
        params_.realRound = params_.round;
    } else {
        params_.index = params_.coreIdx * (params_.round - 1) + params_.preCoreNum;
        params_.realRound = params_.round - 1;
    }
    params_.nIndex = params_.index;
    params_.coreOffsetN = params_.nIndex * matmulTilingData_->matmulTiling.singleCoreN;
}

__aicore__ inline void MatmulSingleCoreSplitKAL1FullLoadBlock::UpdateBlockCnt()
{
    params_.nIndex = params_.index;
    params_.coreOffsetN = params_.nIndex * matmulTilingData_->matmulTiling.singleCoreN;
    if (params_.index == (params_.totalCnt - 1)) {
        params_.nCoreUse = params_.nCoreTail;
    } else {
        params_.nCoreUse = matmulTilingData_->matmulTiling.singleCoreN;
    }
    params_.innerLoopN = MMV3DivCeil(params_.nCoreUse, params_.innerBlockN);
}

__aicore__ inline void MatmulSingleCoreSplitKAL1FullLoadBlock::UpdateBlockParamsN(uint64_t innerNIndex)
{
    params_.nCoreUse = params_.innerBlockN;
    if (innerNIndex == params_.innerLoopN - 1) {
        uint64_t nTotalUse = params_.nIndex == (params_.nCnt - 1) ?
            params_.nCoreTail : matmulTilingData_->matmulTiling.singleCoreN;
        params_.nCoreUse = nTotalUse - innerNIndex * params_.innerBlockN;
    }
}

__aicore__ inline void MatmulSingleCoreSplitKAL1FullLoadBlock::UpdateBlockParamsK(uint64_t kIndex)
{
    if (kIndex == params_.loopK - 1) {
        params_.kCoreUse = params_.kCoreTail;
        params_.currentKBlockSize = params_.kCoreTail;
    } else {
        params_.kCoreUse = matmulTilingData_->matmulTiling.singleCoreK;
        params_.currentKBlockSize = matmulTilingData_->matmulTiling.singleCoreK;
    }
    params_.currentKBlockStart = kIndex * matmulTilingData_->matmulTiling.singleCoreK;
}

__aicore__ inline void MatmulSingleCoreSplitKAL1FullLoadBlock::UpdateBlockIndex()
{
    params_.index += 1;
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE>
__aicore__ inline void MatmulSingleCoreSplitKAL1FullLoadBlock::CalcGMOffset(
    uint64_t kIndex, uint64_t innerNIndex)
{
    uint64_t nShiftOffset = params_.coreOffsetN + innerNIndex * params_.innerBlockN;

    if constexpr (B_TYPE::format == CubeFormat::ND) {
        if (params_.isTransposeB) {
            offset_.offsetB = params_.currentKBlockStart +
                nShiftOffset * matmulTilingData_->matmulTiling.Kb;
        } else {
            offset_.offsetB = nShiftOffset +
                params_.currentKBlockStart * matmulTilingData_->matmulTiling.N;
        }
    } else if constexpr (B_TYPE::format == CubeFormat::NZ) {
        if (params_.isTransposeB) {
            offset_.offsetB = params_.currentKBlockStart * params_.alignedOriN +
                nShiftOffset * params_.c0Size;
        } else {
            offset_.offsetB = nShiftOffset * params_.alignedKbSize +
                params_.currentKBlockStart * params_.c0Size;
        }
    }

    offset_.offsetC = params_.coreOffsetN + innerNIndex * params_.innerBlockN;
    if constexpr (C_TYPE::format == CubeFormat::ND) {
        offset_.offsetC = params_.coreOffsetN + innerNIndex * params_.innerBlockN;
    }

    offset_.offsetBias = params_.coreOffsetN + innerNIndex * params_.innerBlockN;
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE>
__aicore__ inline void MatmulSingleCoreSplitKAL1FullLoadBlock::CalcAL1Offset(uint64_t kIndex)
{
    params_.currentKBlockStart = kIndex * matmulTilingData_->matmulTiling.singleCoreK;
    if (kIndex == params_.loopK - 1) {
        params_.currentKBlockSize = params_.kCoreTail;
    } else {
        params_.currentKBlockSize = matmulTilingData_->matmulTiling.singleCoreK;
    }
}

#endif // __OP_KERNEL_MATMUL_V3_SC_SPLITK_AL1_FULLLOAD_BLOCK_H__