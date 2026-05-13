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
 * \file qbmm_block_scheduler.h
 * \brief
 */

#pragma once

#include "./block_scheduler_utils.h"
#include "./block_scheduler_policy.h"
#include "../utils/common_utils.h"

namespace Cmct {
namespace Gemm {
namespace Block {

template <class ProblemShape_, class L1TileShape_, class L0TileShape_, uint64_t FullLoadMode_, bool TransA_, bool TransB_, class AType_>
class BlockSchedulerQuantBatchMatmulV3 {
public:
    int64_t m_{0};
    int64_t n_{0};
    int64_t k_{0};
    int64_t baseM_{0};
    int64_t baseN_{0};
    int64_t mCnt_{0};
    int64_t nCnt_{0};
    int64_t totalCnt_{0};
    int64_t mBaseNormCnt_{0};
    int64_t nBaseNormCnt_{0};
    int64_t mBaseTailMain_{0};
    int64_t nBaseTailMain_{0};
    int64_t mBaseTailLast_{0};
    int64_t nBaseTailLast_{0};
    int64_t mCoreNum_{0};
    int64_t mTailCoreNum_{0};
    int64_t blockIdx_{AscendC::GetBlockIdx() / AscendC::GetTaskRation()};
    int64_t blockNum_{AscendC::GetBlockNum()};
    int64_t startBlockIdx_{0};
    int64_t endBlockIdx_{0};
    int64_t roundIdx_{0};
    int64_t round_{0};
    int64_t mTailTile_{1}; // init value must be 1
    int64_t nTailTile_{1}; // init value must be 1
    int64_t totalTailTile_{1}; // init value must be 1
    int64_t mainRow_{0};

    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = AscendC::Coord<int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = ProblemShape_;
    using AType = AType_;

    constexpr static uint64_t A_FULL_LOAD_MODE = 1;
    constexpr static bool IS_FP4 = AscendC::IsSameType<AType, fp4x2_e2m1_t>::value;
    constexpr static int64_t C0_SIZE = IS_FP4 ? C0_SIZE_B4 : C0_SIZE_B8;
    constexpr static int64_t C0_MASK = C0_SIZE - 1;
    constexpr static int64_t BLOCK_CUBE_SHIFT = 4;
    constexpr static int64_t BLOCK_CUBE_MASK = AscendC::BLOCK_CUBE - 1;
    constexpr static int64_t EVEN_ALIGN_MASK = 1;
    constexpr static int64_t PARITY_MASK = 1;
    constexpr static int64_t CEIL_POWER_SHIFT_1 = 1;
    constexpr static int64_t CEIL_POWER_SHIFT_2 = 2;
    constexpr static int64_t CEIL_POWER_SHIFT_4 = 4;

    struct Params {
        int64_t baseM;
        int64_t baseN;
        int64_t mTailTile;
        int64_t nTailTile;
        int64_t mBaseTailSplitCnt;
        int64_t nBaseTailSplitCnt;
        int64_t mTailMain;
        int64_t nTailMain;
    };

    static constexpr int64_t WINDOW_LEN = 4;
    static constexpr int64_t WINDOW_SHIFT = 2;
    static constexpr int64_t WINDOW_MASK = WINDOW_LEN - 1;

public:
    __aicore__ inline BlockSchedulerQuantBatchMatmulV3(const ProblemShape &shape, const Params &params)
    {
        m_ = shape.m;
        n_ = shape.n;
        k_ = shape.k;
        baseM_ = static_cast<int64_t>(params.baseM);
        baseN_ = static_cast<int64_t>(params.baseN);
        mCnt_ = Cmct::Gemm::CeilDiv(m_, baseM_);
        nCnt_ = Cmct::Gemm::CeilDiv(n_, baseN_);
        totalCnt_ = mCnt_ * nCnt_;
        mCoreNum_ = Cmct::Gemm::Min(WINDOW_LEN, mCnt_);
        mainRow_ = mCoreNum_ == WINDOW_LEN ? (mCnt_ >> WINDOW_SHIFT) - 1 : mCnt_ / mCoreNum_ - 1;
        mTailCoreNum_ =
            mCnt_ - (mCoreNum_ == WINDOW_LEN ? (mainRow_ << WINDOW_SHIFT) : mCoreNum_ * mainRow_);
        endBlockIdx_ = (totalCnt_ - 1) % blockNum_;
        round_ = Cmct::Gemm::CeilDiv(totalCnt_, blockNum_);
        if (blockIdx_ > endBlockIdx_) {
            round_ -= 1;
        }
        if constexpr (!TransA_) {
            mBaseNormCnt_ = mCnt_ - params.mBaseTailSplitCnt;
            int64_t mMergeSize = m_ - mBaseNormCnt_ * baseM_;
            mBaseTailMain_ = params.mBaseTailSplitCnt == 1 ? mMergeSize : params.mTailMain;
            mBaseTailLast_ = mMergeSize - (params.mBaseTailSplitCnt - 1) * mBaseTailMain_;
        } else {
            mBaseTailMain_ = m_ - (mCnt_ - 1) * baseM_;
        }
        if constexpr (TransB_) {
            nBaseNormCnt_ = nCnt_ - params.nBaseTailSplitCnt;
            int64_t nMergeSize = n_ - nBaseNormCnt_ * baseN_;
            nBaseTailMain_ = params.nBaseTailSplitCnt == 1 ? nMergeSize : params.nTailMain;
            nBaseTailLast_ = nMergeSize - (params.nBaseTailSplitCnt - 1) * nBaseTailMain_;
        } else {
            nBaseTailMain_ = n_ - (nCnt_ - 1) * baseN_;
        }
    }

    __aicore__ inline void UpdateTailTile(uint32_t mTailTile, uint32_t nTailTile)
    {
        mTailTile_ = mTailTile;
        nTailTile_ = nTailTile;
        totalTailTile_ = mTailTile * nTailTile;
        int64_t newEndBlockIdx =
            endBlockIdx_ + AscendC::Std::min(totalCnt_, endBlockIdx_ + 1) * (totalTailTile_ - 1);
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

    __aicore__ inline int64_t GetTotalCnt() const
    {
        return totalCnt_;
    }

    __aicore__ inline int64_t GetEndBlockIdx() const
    {
        return endBlockIdx_;
    }

    /**
     * @brief Round the input value up to the smallest power of two.
     *
     * Modifies the input value in place so that it becomes the smallest
     * power of two greater than or equal to its original value.
     * This implementation uses a bit-smearing technique and assumes
     * the input value is in the range [1, 256].
     *
     * @param inputValue  Input value to be rounded up.
     */
    __aicore__ inline static void CeilPowerOfTwo(int64_t& inputValue)
    {
        inputValue--;
        inputValue |= inputValue >> CEIL_POWER_SHIFT_1;
        inputValue |= inputValue >> CEIL_POWER_SHIFT_2;
        inputValue |= inputValue >> CEIL_POWER_SHIFT_4;
        inputValue++;
    }

    __aicore__ inline void CalSingleCoreShapeByCoord(
        int64_t& singleCoreM, int64_t& singleCoreN, const BlockCoord& blockCoord) const
    {
        if constexpr (!TransA_) {
            if (Get<MNK_M>(blockCoord) >= mBaseNormCnt_) {
                singleCoreM = Get<MNK_M>(blockCoord) < mCnt_ - 1 ? mBaseTailMain_ : mBaseTailLast_;
            }
        } else {
            if (Get<MNK_M>(blockCoord) == mCnt_ - 1) {
                singleCoreM = mBaseTailMain_;
            }
        }
        if constexpr (TransB_) {
            if (Get<MNK_N>(blockCoord) >= nBaseNormCnt_) {
                singleCoreN = Get<MNK_N>(blockCoord) < nCnt_ - 1 ? nBaseTailMain_ : nBaseTailLast_;
            }
        } else {
            if (Get<MNK_N>(blockCoord) == nCnt_ - 1) {
                singleCoreN = nBaseTailMain_;
            }
        }
    }

    template <QuantBatchMatmul::QuantMode aQuantMode, QuantBatchMatmul::QuantMode bQuantMode,
              CubeFormat formatB = CubeFormat::ND>
    __aicore__ inline BlockShape GetBlockShape(const BlockCoord& blockCoord)
    {
        int64_t singleCoreM = baseM_;
        int64_t singleCoreN = baseN_;
        CalSingleCoreShapeByCoord(singleCoreM, singleCoreN, blockCoord);

        if (totalTailTile_ == 1 || roundIdx_ < round_) {
            return {singleCoreM, singleCoreN, 0, 0};
        }

        int64_t singleCoreMSplit = Cmct::Gemm::CeilDiv(singleCoreM, mTailTile_);
        int64_t singleCoreNSplit = Cmct::Gemm::CeilDiv(singleCoreN, nTailTile_);
        if constexpr (IS_FP4) {
            singleCoreMSplit = (singleCoreMSplit + EVEN_ALIGN_MASK) & ~EVEN_ALIGN_MASK;
        }
        if constexpr (IS_FP4) {
            singleCoreNSplit = (singleCoreNSplit + EVEN_ALIGN_MASK) & ~EVEN_ALIGN_MASK;
        }
        if constexpr (
            (aQuantMode == QuantBatchMatmul::QuantMode::PERGROUP_MODE ||
             aQuantMode == QuantBatchMatmul::QuantMode::PERBLOCK_MODE) &&
            TransA_) {
            singleCoreMSplit = PER_BLOCK_SIZE << (singleCoreMSplit > PER_BLOCK_SIZE);
        } else if constexpr (aQuantMode == QuantBatchMatmul::QuantMode::PERBLOCK_MODE) {
            CeilPowerOfTwo(singleCoreMSplit);
        }
        if constexpr (bQuantMode == QuantBatchMatmul::QuantMode::PERBLOCK_MODE) {
            if constexpr (!TransB_) { // (k, n)
                singleCoreNSplit = PER_BLOCK_SIZE << (singleCoreNSplit > PER_BLOCK_SIZE);
            } else {
                CeilPowerOfTwo(singleCoreNSplit);
            }
        }

        if constexpr (formatB == CubeFormat::NZ) {
            if constexpr (!TransB_) {
                singleCoreNSplit = (singleCoreNSplit + C0_MASK) & (~C0_MASK);
            } else {
                singleCoreNSplit = (singleCoreNSplit + BLOCK_CUBE_MASK) & (~BLOCK_CUBE_MASK);
            }
        }

        int64_t mSplitAddrOffset = ((blockIdx_ % totalTailTile_) % mTailTile_) * singleCoreMSplit;
        int64_t nSplitAddrOffset = 0;
        if constexpr (FullLoadMode_ == A_FULL_LOAD_MODE) {
            nSplitAddrOffset = (blockIdx_ / mCnt_ % nTailTile_) * singleCoreNSplit;
        } else {
            nSplitAddrOffset = ((blockIdx_ % totalTailTile_) / mTailTile_) * singleCoreNSplit;
        }
        if (mSplitAddrOffset >= singleCoreM || nSplitAddrOffset >= singleCoreN) {
            return {0, 0, 0, 0};
        }
        singleCoreM = Cmct::Gemm::Min(singleCoreM - mSplitAddrOffset, singleCoreMSplit);
        singleCoreN = Cmct::Gemm::Min(singleCoreN - nSplitAddrOffset, singleCoreNSplit);
        return {singleCoreM, singleCoreN, mSplitAddrOffset, nSplitAddrOffset};
    }

    __aicore__ inline AscendC::Std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> GetLoadBalanceInfo() const
    {
        return {static_cast<uint32_t>(mBaseNormCnt_), static_cast<uint32_t>(mBaseTailMain_),
                static_cast<uint32_t>(nBaseNormCnt_), static_cast<uint32_t>(nBaseTailMain_)};
    }

    __aicore__ inline void UpdateNextBatchBlockRoundParams()
    {
        startBlockIdx_ = endBlockIdx_ + 1 == blockNum_ ? 0 : (endBlockIdx_ + 1);
        endBlockIdx_ = (totalCnt_ + startBlockIdx_ - 1) % blockNum_;

        roundIdx_ = 0;
        round_ = Cmct::Gemm::CeilDiv(totalCnt_, blockNum_);
        if (startBlockIdx_ > endBlockIdx_ && (blockIdx_ > endBlockIdx_ && blockIdx_ < startBlockIdx_)) {
            round_ -= 1;
        } else if (startBlockIdx_ <= endBlockIdx_ && (blockIdx_ > endBlockIdx_ || blockIdx_ < startBlockIdx_)) {
            round_ -= 1;
        }
    }

    __aicore__ inline bool GetTileIdx(BlockCoord &blockCoord)
    {
        if (roundIdx_ >= round_) {
            return false;
        }

        int64_t tileIdx =
            ((roundIdx_ == round_ - 1) ? blockIdx_ / totalTailTile_ : blockIdx_) + roundIdx_ * blockNum_;
        if constexpr (FullLoadMode_ == A_FULL_LOAD_MODE) {
            Get<MNK_M>(blockCoord) = blockIdx_ % mCnt_;
            Get<MNK_N>(blockCoord) = roundIdx_ * blockNum_ / mCnt_ % nCnt_ + blockIdx_ / mCnt_ /
                                     ((roundIdx_ == round_ - 1) ? nTailTile_ : 1);
            roundIdx_++;
            return true;
        }
        if (blockIdx_ < startBlockIdx_) {
            tileIdx += blockNum_ - startBlockIdx_;
        } else if (endBlockIdx_ + 1 >= totalTailTile_ * totalCnt_) {
            tileIdx -= startBlockIdx_ / totalTailTile_;
        } else {
            tileIdx -= startBlockIdx_;
        }
        int64_t rowIdx = tileIdx / nCnt_;
        rowIdx = mCoreNum_ == WINDOW_LEN ? (rowIdx >> WINDOW_SHIFT) : (rowIdx / mCoreNum_);
        if (rowIdx < mainRow_) {
            if (mCoreNum_ == WINDOW_LEN) {
                Get<MNK_M>(blockCoord) = (rowIdx << WINDOW_SHIFT) + (tileIdx & WINDOW_MASK);
                Get<MNK_N>(blockCoord) = (tileIdx >> WINDOW_SHIFT) % nCnt_;
            } else {
                Get<MNK_M>(blockCoord) = rowIdx * mCoreNum_ + tileIdx % mCoreNum_;
                Get<MNK_N>(blockCoord) = (tileIdx / mCoreNum_) % nCnt_;
            }
        } else {
            rowIdx = mainRow_;
            int64_t mainTile = mCoreNum_ == WINDOW_LEN ? (mainRow_ << WINDOW_SHIFT) : (mainRow_ * mCoreNum_);
            int64_t tailIdx = tileIdx - mainTile * nCnt_;
            Get<MNK_M>(blockCoord) = mainTile + tailIdx % mTailCoreNum_;
            Get<MNK_N>(blockCoord) = (tailIdx / mTailCoreNum_) % nCnt_;
        }
        if (rowIdx & PARITY_MASK) {
            Get<MNK_N>(blockCoord) = nCnt_ - 1 - Get<MNK_N>(blockCoord);
        }
        roundIdx_++;
        return true;
    }
};

template <class ProblemShape_, class L1TileShape_, class L0TileShape_, bool TransA_, bool TransB_, class AType_>
struct BlockSchedulerSelector<ProblemShape_, L1TileShape_, L0TileShape_, Cmct::Gemm::QuantBatchMatmulV3Scheduler<>,
                              TransA_, TransB_, AType_> {
    using SchedulerOp = BlockSchedulerQuantBatchMatmulV3<ProblemShape_, L1TileShape_, L0TileShape_, 0, TransA_, TransB_, AType_>;
};

template <class ProblemShape_, class L1TileShape_, class L0TileShape_, bool TransA_, bool TransB_, class AType_>
struct BlockSchedulerSelector<ProblemShape_, L1TileShape_, L0TileShape_, Cmct::Gemm::QuantBatchMatmulV3Scheduler<A_FULL_LOAD_MODE>,
                              TransA_, TransB_, AType_> {
    using SchedulerOp = BlockSchedulerQuantBatchMatmulV3<ProblemShape_, L1TileShape_, L0TileShape_, A_FULL_LOAD_MODE, TransA_, TransB_, AType_>;
};
}  // namespace Block
}  // namespace Gemm
}  // namespace Cmct
