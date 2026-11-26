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
 * \file block_scheduler_hadamard_dynamic_quant_v3.h
 * \brief
 */

#ifndef CMCT_BLOCK_SCHEDULER_HADAMARD_DYNAMIC_QUANT_V3_BUILTIN_H
#define CMCT_BLOCK_SCHEDULER_HADAMARD_DYNAMIC_QUANT_V3_BUILTIN_H

#include "cmct/block/block_scheduler_policy.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/utils/common_utils.h"
#include "hadamard_dynamic_quant_v3_tiling_data.h"
namespace Cmct {
namespace Gemm {
namespace Block {
template <class ProblemShape_, class L1TileShape_, class L0TileShape_, int64_t FullLoadMode_ = 0>
class BlockSchedulerHadamardDynamicQuantV3BuiltIn {
public:
    uint32_t k_{0};
    uint32_t m_{0};
    uint32_t n_{0};
    uint32_t b_{0};
    uint32_t mL1_{0};
    uint32_t kL1_{0};
    uint32_t nL1_{0};
    uint32_t baseM_{0};
    uint32_t baseN_{0};
    uint32_t baseK_{0};

    uint32_t nKRatio_{0};
    uint32_t tailML1_{0};
    uint32_t nGroup_{1};  // 单tile合并的Hadamard块数
    uint32_t nGroups_{1}; // B / nGroup，tile沿N方向的分组数

    uint32_t blockNum_{1};
    uint32_t mNum_{0};
    uint32_t totalM_{0};

    uint32_t loopM_{0};
    uint32_t tailM_{0};

    static constexpr uint64_t BLOCK_SIZE_16 = 16UL;
    static constexpr uint64_t BLOCK_SIZE_32 = 32UL;
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockL1L0Shape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = AscendC::Coord<int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = ProblemShape_;
    struct Params {
        const HadamardDynamicQuantV3Opt::HadamardDynamicQuantV3TilingData* tilingData;
    };

public:
    __aicore__ inline BlockSchedulerHadamardDynamicQuantV3BuiltIn(const ProblemShape& shape, int64_t blockNum,
                                                                  const Params& params)
    {
        m_ = shape.m;
        n_ = shape.n; // x :(m_,n_)
        k_ = shape.k; // sign_h: (k_,k_)
        b_ = shape.b;
        mL1_ = params.tilingData->mL1; // m_line * nKRatio
        kL1_ = params.tilingData->kL1; // K
        nL1_ = params.tilingData->nL1; // K
        baseM_ = params.tilingData->baseM;
        baseN_ = params.tilingData->baseN;
        baseK_ = params.tilingData->baseK;
        nKRatio_ = params.tilingData->nKRatio;
        nGroup_ = (b_ > 1 && params.tilingData->nGroup > 0) ? params.tilingData->nGroup : 1;
        nGroups_ = (nGroup_ > 1) ? (b_ / nGroup_) : b_;

        blockNum_ = (blockNum > 0) ? static_cast<uint32_t>(blockNum) : 1;
        if (b_ > 1) {
            mNum_ = (m_ + mL1_ - 1) / mL1_;
            totalM_ = mNum_ * nGroups_;
            loopM_ = (totalM_ + blockNum_ - 1) / blockNum_;
            tailM_ = totalM_ % blockNum_;
            return;
        }
        tailML1_ = params.tilingData->tailML1;
        uint32_t totalDataM = m_ * nKRatio_;
        totalM_ = (totalDataM + mL1_ - 1) / mL1_;
    }

    __aicore__ inline int64_t GetTileNum() { return totalM_; }

    __aicore__ inline AscendC::Shape<int64_t, int64_t, int64_t, int64_t> GetTileL1Shape() { return {mL1_, nL1_, kL1_, 1}; }

    __aicore__ inline AscendC::Shape<int64_t, int64_t, int64_t, int64_t> GetTileL0Shape() { return {baseM_, baseN_, baseK_, 1}; }

    // 连续 m 分块调度：每核领取一段连续的 m 区间，块内按组优先枚举
    // （先跑完一个 Hadamard 组再切下一组），负载均衡且 B 每核仅重载 nGroups 次。
    __aicore__ inline int64_t GetMyMStart(int64_t blockIdx, int64_t blockNum, int64_t& mCnt)
    {
        int64_t totalM = static_cast<int64_t>(mNum_);
        if (blockNum <= 0 || blockIdx < 0 || blockIdx >= blockNum) {
            mCnt = 0;
            return 0;
        }
        int64_t base = totalM / blockNum;
        int64_t extra = totalM % blockNum;
        mCnt = base + ((blockIdx < extra) ? 1 : 0);
        return blockIdx * base + ((blockIdx < extra) ? blockIdx : extra);
    }

    __aicore__ inline int64_t GetMyTileNum(int64_t blockIdx, int64_t blockNum)
    {
        int64_t mCnt = 0;
        GetMyMStart(blockIdx, blockNum, mCnt);
        int64_t groups = (nGroups_ > 0) ? nGroups_ : 1;
        return mCnt * groups;
    }

    __aicore__ inline int64_t GetMyTileIdx(int64_t blockIdx, int64_t blockNum, int64_t n)
    {
        int64_t mCnt = 0;
        int64_t mStart = GetMyMStart(blockIdx, blockNum, mCnt);
        int64_t groups = (nGroups_ > 0) ? nGroups_ : 1;
        if (mCnt <= 0) {
            return 0;
        }
        int64_t gIdx = n / mCnt;
        int64_t mIdx = mStart + n % mCnt;
        return mIdx * groups + gIdx;
    }

    // MX量化固定使用rint + scaleAlg 0，不对外开放
    __aicore__ inline int64_t GetAxis() { return -1; }

    __aicore__ inline int64_t GetRoundMode() { return 4; }

    __aicore__ inline int64_t GetScaleAlg() { return 0; }

    __aicore__ inline float GetDstTypeMax() { return 0.0f; }

    __aicore__ inline float GetInvDstTypeMax() { return 0.0f; }

    __aicore__ inline int64_t GetBlockNum(int64_t blockNum)
    {
        int64_t tilingBlockNum = 0;
        if (totalM_ < blockNum) {
            tilingBlockNum = totalM_;
        } else {
            tilingBlockNum = blockNum;
        }
        return tilingBlockNum;
    }

    __aicore__ inline void DecodeTile(int64_t tileIdx, int64_t& mIdx, int64_t& gIdx) const
    {
        if (b_ > 1 && nGroup_ <= 2) {
            // group-major：连续tileIdx优先落在同一Hadamard分组内，便于B常驻L0B
            gIdx = (mNum_ == 0) ? 0 : (tileIdx / mNum_);
            mIdx = (mNum_ == 0) ? 0 : (tileIdx % mNum_);
        } else {
            mIdx = tileIdx / nGroups_;
            gIdx = tileIdx % nGroups_;
        }
    }

    __aicore__ inline BlockL1L0Shape GetBlockShape(int64_t tileIdx)
    {
        int64_t blkN = nL1_;
        int64_t blkK = kL1_;
        int64_t blkM = mL1_;

        if (b_ > 1) {
            int64_t mIdx = 0;
            int64_t gIdx = 0;
            DecodeTile(tileIdx, mIdx, gIdx);
            if (mIdx == mNum_ - 1) {
                blkM = m_ - (mNum_ - 1) * mL1_;
            }
        } else if (tileIdx == static_cast<int64_t>(totalM_) - 1) {
            blkM = tailML1_;
        }

        return {blkM, blkN, blkK, mL1_, baseM_, baseN_};
    }

    __aicore__ inline int64_t GetOffset(int64_t tileIdx)
    {
        if (b_ > 1) {
            int64_t mIdx = 0;
            int64_t gIdx = 0;
            DecodeTile(tileIdx, mIdx, gIdx);
            return mIdx * mL1_ * b_ + gIdx * nGroup_;
        }
        return tileIdx * mL1_;
    }

    __aicore__ inline int64_t GetRotOffset(int64_t tileIdx)
    {
        if (b_ == 1) {
            return 0;
        }
        int64_t mIdx = 0;
        int64_t gIdx = 0;
        DecodeTile(tileIdx, mIdx, gIdx);
        return gIdx * nGroup_ * k_ * k_;
    }

    __aicore__ inline BlockCoord GetBlockCoord(int tileIdx) { return {0, 0, 0, 0}; }
};

template <class ProblemShape_, class L1TileShape_, class L0TileShape_, bool TransA_, bool TransB_>
struct BlockSchedulerSelector<ProblemShape_, L1TileShape_, L0TileShape_, Cmct::Gemm::BuiltInRotateQuantScheduler,
                              TransA_, TransB_> {
    using SchedulerOp = BlockSchedulerHadamardDynamicQuantV3BuiltIn<ProblemShape_, L1TileShape_, L0TileShape_>;
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
#endif
