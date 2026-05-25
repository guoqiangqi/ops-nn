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
 * \file grouped_matmul_fp4_pair_accum_controller.h
 * \brief Initial standalone controller for FP4 E1M2 pair-accum matmul.
 */
#pragma once

#include "fp4_pair_accum_basic_block.h"

using AscendC::GetBlockIdx;

namespace WeightQuantBatchMatmulV2::Arch35::Fp4PairAccum {

struct Fp4PairAccumBlockCoord {
    uint64_t mIdx;
    uint64_t nIdx;
};

struct Fp4PairAccumBlockShape {
    uint64_t mSize;
    uint64_t nSize;
    uint64_t mSplitAddrOffset;
    uint64_t nSplitAddrOffset;
};

class Fp4PairAccumBlockScheduler {
public:
    __aicore__ inline Fp4PairAccumBlockScheduler(
        const Fp4PairAccumTiling& tiling, uint64_t blockIdx, uint64_t blockNum);
    __aicore__ inline bool GetTileIdx(Fp4PairAccumBlockCoord& blockCoord);
    __aicore__ inline Fp4PairAccumBlockShape GetBlockShape(const Fp4PairAccumBlockCoord& blockCoord);

private:
    __aicore__ inline void UpdateTailTile(uint64_t mTailTile, uint64_t nTailTile);
    __aicore__ inline uint64_t MinValue(uint64_t lhs, uint64_t rhs)
    {
        return lhs < rhs ? lhs : rhs;
    }

private:
    uint64_t mSize_{0};
    uint64_t nSize_{0};
    uint64_t baseM_{FP4_PAIR_ACCUM_L1_M};
    uint64_t baseN_{FP4_PAIR_ACCUM_L1_N};
    uint64_t mCnt_{0};
    uint64_t nCnt_{0};
    uint64_t totalCnt_{0};
    uint64_t mBaseTail_{0};
    uint64_t nBaseTail_{0};
    uint64_t mCoreNum_{0};
    uint64_t mTailCoreNum_{0};
    uint64_t mainRow_{0};
    uint64_t blockIdx_{0};
    uint64_t blockNum_{1};
    uint64_t endBlockIdx_{0};
    uint64_t roundIdx_{0};
    uint64_t round_{0};
    uint64_t mTailTile_{1};
    uint64_t nTailTile_{1};
    uint64_t totalTailTile_{1};
};

__aicore__ inline Fp4PairAccumBlockScheduler::Fp4PairAccumBlockScheduler(
    const Fp4PairAccumTiling& tiling, uint64_t blockIdx, uint64_t blockNum)
{
    mSize_ = tiling.mSize;
    nSize_ = tiling.nSize;
    blockIdx_ = blockIdx;
    blockNum_ = blockNum == 0 ? static_cast<uint64_t>(1) : blockNum;
    mCnt_ = Fp4PairAccumCeilDiv(mSize_, baseM_);
    nCnt_ = Fp4PairAccumCeilDiv(nSize_, baseN_);
    totalCnt_ = mCnt_ * nCnt_;
    if (totalCnt_ == 0) {
        return;
    }

    mCoreNum_ = MinValue(FP4_PAIR_ACCUM_M_WINDOW, mCnt_);
    mainRow_ = mCnt_ / mCoreNum_ - 1;
    mTailCoreNum_ = mCnt_ - mCoreNum_ * mainRow_;
    mBaseTail_ = mSize_ - (mCnt_ - 1) * baseM_;
    nBaseTail_ = nSize_ - (nCnt_ - 1) * baseN_;
    endBlockIdx_ = (totalCnt_ - 1) % blockNum_;
    round_ = Fp4PairAccumCeilDiv(totalCnt_, blockNum_);
    if (blockIdx_ > endBlockIdx_) {
        round_ -= 1;
    }

    uint64_t mTailTile = tiling.mTailTile == 0 ? static_cast<uint64_t>(1) : tiling.mTailTile;
    uint64_t nTailTile = tiling.nTailTile == 0 ? static_cast<uint64_t>(1) : tiling.nTailTile;
    uint64_t totalTailTile = mTailTile * nTailTile;
    if (totalTailTile > 1 && (endBlockIdx_ + 1) * totalTailTile <= blockNum_) {
        UpdateTailTile(mTailTile, nTailTile);
    }
}

__aicore__ inline void Fp4PairAccumBlockScheduler::UpdateTailTile(uint64_t mTailTile, uint64_t nTailTile)
{
    mTailTile_ = mTailTile;
    nTailTile_ = nTailTile;
    totalTailTile_ = mTailTile_ * nTailTile_;
    uint64_t tailOriCnt = MinValue(totalCnt_, endBlockIdx_ + 1);
    uint64_t newEndBlockIdx = endBlockIdx_ + tailOriCnt * (totalTailTile_ - 1);
    if (blockIdx_ > endBlockIdx_ && blockIdx_ <= newEndBlockIdx) {
        round_ += 1;
    }
    if (blockIdx_ > newEndBlockIdx) {
        mTailTile_ = 1;
        nTailTile_ = 1;
        totalTailTile_ = 1;
    }
    endBlockIdx_ = newEndBlockIdx;
}

__aicore__ inline bool Fp4PairAccumBlockScheduler::GetTileIdx(Fp4PairAccumBlockCoord& blockCoord)
{
    if (roundIdx_ >= round_) {
        return false;
    }

    uint64_t newBlockIdx = (roundIdx_ == round_ - 1) ? blockIdx_ / totalTailTile_ : blockIdx_;
    uint64_t tileIdx = newBlockIdx + roundIdx_ * blockNum_;
    uint64_t rowIdx = tileIdx / nCnt_ / mCoreNum_;
    if (rowIdx < mainRow_) {
        blockCoord.mIdx = rowIdx * mCoreNum_ + tileIdx % mCoreNum_;
        blockCoord.nIdx = (tileIdx / mCoreNum_) % nCnt_;
    } else {
        rowIdx = mainRow_;
        uint64_t tailIdx = tileIdx - mainRow_ * mCoreNum_ * nCnt_;
        blockCoord.mIdx = mainRow_ * mCoreNum_ + tailIdx % mTailCoreNum_;
        blockCoord.nIdx = (tailIdx / mTailCoreNum_) % nCnt_;
    }
    if ((rowIdx & 1) != 0) {
        blockCoord.nIdx = nCnt_ - 1 - blockCoord.nIdx;
    }
    roundIdx_++;
    return true;
}

__aicore__ inline Fp4PairAccumBlockShape Fp4PairAccumBlockScheduler::GetBlockShape(
    const Fp4PairAccumBlockCoord& blockCoord)
{
    uint64_t singleCoreM = blockCoord.mIdx == mCnt_ - 1 ? mBaseTail_ : baseM_;
    uint64_t singleCoreN = blockCoord.nIdx == nCnt_ - 1 ? nBaseTail_ : baseN_;
    if (totalTailTile_ == 1 || roundIdx_ < round_) {
        return {singleCoreM, singleCoreN, 0, 0};
    }

    uint64_t singleCoreMSplit = Fp4PairAccumCeilDiv(singleCoreM, mTailTile_);
    uint64_t singleCoreNSplit = Fp4PairAccumCeilDiv(singleCoreN, nTailTile_);
    uint64_t mSplitIdx = (blockIdx_ % totalTailTile_) % mTailTile_;
    uint64_t nSplitIdx = (blockIdx_ % totalTailTile_) / mTailTile_;
    uint64_t mSplitAddrOffset = mSplitIdx * singleCoreMSplit;
    uint64_t nSplitAddrOffset = nSplitIdx * singleCoreNSplit;
    if (mSplitAddrOffset >= singleCoreM || nSplitAddrOffset >= singleCoreN) {
        return {0, 0, 0, 0};
    }
    singleCoreM = MinValue(singleCoreM - mSplitAddrOffset, singleCoreMSplit);
    singleCoreN = MinValue(singleCoreN - nSplitAddrOffset, singleCoreNSplit);
    return {singleCoreM, singleCoreN, mSplitAddrOffset, nSplitAddrOffset};
}

template <typename xType, typename yType, typename biasType>
class GMMFp4PairAccumController {
public:
    __aicore__ inline GMMFp4PairAccumController() {}
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR scaleA, GM_ADDR scaleB, GM_ADDR bias, GM_ADDR y,
                                TPipe* pipe);
    __aicore__ inline void Process();

private:
    Fp4PairAccumTiling tiling_;
    uint64_t cubeBlockIdx_;
    Fp4PairAccumBasicBlock<xType, yType, biasType> basicBlock_;
};

template <typename xType, typename yType, typename biasType>
__aicore__ inline void GMMFp4PairAccumController<xType, yType, biasType>::Init(
    GM_ADDR a, GM_ADDR b, GM_ADDR scaleA, GM_ADDR scaleB, GM_ADDR bias, GM_ADDR y, TPipe* pipe)
{
    tiling_ = GetFp4PairAccumMockTiling();
    cubeBlockIdx_ = GetBlockIdx();
    if ASCEND_IS_AIV {
        cubeBlockIdx_ = cubeBlockIdx_ / AscendC::GetTaskRation();
    }
    basicBlock_.UpdateGlobalAddr(reinterpret_cast<__gm__ xType*>(a), reinterpret_cast<__gm__ xType*>(b),
                                 reinterpret_cast<__gm__ fp8_e8m0_t*>(scaleA),
                                 reinterpret_cast<__gm__ fp8_e8m0_t*>(scaleB),
                                 reinterpret_cast<__gm__ biasType*>(bias), reinterpret_cast<__gm__ yType*>(y));
    basicBlock_.Init(tiling_, pipe);
}

template <typename xType, typename yType, typename biasType>
__aicore__ inline void GMMFp4PairAccumController<xType, yType, biasType>::Process()
{
    uint64_t coreNum = tiling_.coreNum == 0 ? static_cast<uint64_t>(1) : tiling_.coreNum;
    uint64_t kL1Size = tiling_.kL1Size == 0 ? FP4_PAIR_ACCUM_DEFAULT_K_L1 : tiling_.kL1Size;

    Fp4PairAccumBlockScheduler scheduler(tiling_, cubeBlockIdx_, coreNum);
    Fp4PairAccumBlockCoord blockCoord = {};
    while (scheduler.GetTileIdx(blockCoord)) {
        Fp4PairAccumBlockShape blockShape = scheduler.GetBlockShape(blockCoord);
        if (blockShape.mSize == 0 || blockShape.nSize == 0) {
            continue;
        }

        Fp4PairAccumOffsetParam param = {};
        param.mSize = tiling_.mSize;
        param.nSize = tiling_.nSize;
        param.kSize = tiling_.kSize;
        param.mOffset = blockCoord.mIdx * FP4_PAIR_ACCUM_L1_M + blockShape.mSplitAddrOffset;
        param.nOffset = blockCoord.nIdx * FP4_PAIR_ACCUM_L1_N + blockShape.nSplitAddrOffset;
        param.kOffset = 0;
        param.mL1Size = blockShape.mSize;
        param.nL1Size = blockShape.nSize;
        param.kL1Size = kL1Size;
        param.scaleKSize = Fp4PairAccumCeilDiv(param.kSize, static_cast<uint64_t>(MX_GROUPSIZE));

        basicBlock_.ComputeBasicBlock(param);
    }

    basicBlock_.End();
}

} // namespace WeightQuantBatchMatmulV2::Arch35::Fp4PairAccum
