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
 * \file weight_quant_batch_matmul_v2_asw_scheduler.h
 * \brief WeightQuantBatchMatmulV2 ASW 场景专用的无 batch 滑窗调度器。
 *        调度语义源自 cmct BlockSchedulerQuantBatchMatmulV3（cmct/block/block_scheduler_qbmm.h），
 *        按本路径约束精简：仅支持 batch == 1、非全载模式、ND 格式。
 *        相对共享版本去掉：批间核轮转（startBlockIdx/UpdateNextBatchBlockRoundParams）、
 *        A/B 全载模式分支、pergroup/perblock 量化模板分支、fp4 与 NZ 格式对齐分支；
 *        保留：WINDOW_LEN=4 滑窗 swizzle、尾块 norm/main/last 计算、尾窗口基本块再切分
 *        （UpdateTailTile）与负载均衡信息输出。
 */
#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif

#include "cmct/utils/common_utils.h"
#include "cmct/utils/tuple_utils.h"
#include "weight_quant_batch_matmul_v2_arch35_tiling_data.h"

namespace WeightQuantBatchMatmulV2::Arch35 {

template <class ProblemShape_, bool TransA_, bool TransB_>
class BlockSchedulerWqbmmAsw {
public:
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = AscendC::Coord<int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = ProblemShape_;
    // 与 host 侧 tiling data 布局一致，kernel 装配层指针直传后解引用按值传入
    using Params = wqbmmv2_tiling::WeightQuantBatchMatmulV2AswSchParams;

    static constexpr int64_t WINDOW_LEN = 4;

    int64_t m_{0};
    int64_t n_{0};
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
    int64_t endBlockIdx_{0};
    int64_t roundIdx_{0};
    int64_t round_{0};
    int64_t mTailTile_{1};     // init value must be 1
    int64_t nTailTile_{1};     // init value must be 1
    int64_t totalTailTile_{1}; // init value must be 1
    int64_t mainRow_{0};

    __aicore__ inline BlockSchedulerWqbmmAsw(const ProblemShape& shape, const Params& params)
    {
        m_ = shape.m;
        n_ = shape.n;
        baseM_ = params.baseM;
        baseN_ = params.baseN;
        mCnt_ = Cmct::Gemm::CeilDiv(m_, baseM_);
        nCnt_ = Cmct::Gemm::CeilDiv(n_, baseN_);
        totalCnt_ = mCnt_ * nCnt_;
        mCoreNum_ = Cmct::Gemm::Min(WINDOW_LEN, mCnt_);
        mainRow_ = mCnt_ / mCoreNum_ - 1;
        mTailCoreNum_ = mCnt_ - mCoreNum_ * mainRow_;
        endBlockIdx_ = (totalCnt_ - 1) % blockNum_;
        round_ = Cmct::Gemm::CeilDiv(totalCnt_, blockNum_);
        if (blockIdx_ > endBlockIdx_) {
            round_ -= 1;
        }
        // ASW tiling 尾块不沿 baseM/baseN 二次切分（mBaseTailSplitCnt/nBaseTailSplitCnt 恒为 1），
        // 共享版本中对应的 TailMain 传参分支在此内联简化
        if constexpr (!TransA_) {
            mBaseNormCnt_ = mCnt_ - 1;
            mBaseTailMain_ = m_ - mBaseNormCnt_ * baseM_;
            mBaseTailLast_ = mBaseTailMain_;
        } else {
            mBaseTailMain_ = m_ - (mCnt_ - 1) * baseM_;
        }
        if constexpr (TransB_) {
            nBaseNormCnt_ = nCnt_ - 1;
            nBaseTailMain_ = n_ - nBaseNormCnt_ * baseN_;
            nBaseTailLast_ = nBaseTailMain_;
        } else {
            nBaseTailMain_ = n_ - (nCnt_ - 1) * baseN_;
        }
    }

    // 尾窗口基本块再切分：尾轮存在空闲核时，将尾块按 mTailTile * nTailTile 分摊给更多核
    __aicore__ inline void UpdateTailTile(uint32_t mTailTile, uint32_t nTailTile)
    {
        mTailTile_ = mTailTile;
        nTailTile_ = nTailTile;
        totalTailTile_ = mTailTile * nTailTile;
        uint64_t tailOriCnt = AscendC::Std::min(totalCnt_, endBlockIdx_ + 1);
        int64_t newEndBlockIdx = endBlockIdx_ + tailOriCnt * (totalTailTile_ - 1);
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

    __aicore__ inline int64_t GetTotalCnt() { return totalCnt_; }

    __aicore__ inline int64_t GetEndBlockIdx() { return endBlockIdx_; }

    __aicore__ inline void CalSingleCoreShapeByCoord(int64_t& singleCoreM, int64_t& singleCoreN,
                                                     const BlockCoord& blockCoord)
    {
        if constexpr (!TransA_) {
            if (Cmct::Gemm::Get<Cmct::Gemm::MNK_M>(blockCoord) >= mBaseNormCnt_) {
                singleCoreM = Cmct::Gemm::Get<Cmct::Gemm::MNK_M>(blockCoord) < mCnt_ - 1 ? mBaseTailMain_ :
                                                                                          mBaseTailLast_;
            }
        } else {
            if (Cmct::Gemm::Get<Cmct::Gemm::MNK_M>(blockCoord) == mCnt_ - 1) {
                singleCoreM = mBaseTailMain_;
            }
        }
        if constexpr (TransB_) {
            if (Cmct::Gemm::Get<Cmct::Gemm::MNK_N>(blockCoord) >= nBaseNormCnt_) {
                singleCoreN = Cmct::Gemm::Get<Cmct::Gemm::MNK_N>(blockCoord) < nCnt_ - 1 ? nBaseTailMain_ :
                                                                                          nBaseTailLast_;
            }
        } else {
            if (Cmct::Gemm::Get<Cmct::Gemm::MNK_N>(blockCoord) == nCnt_ - 1) {
                singleCoreN = nBaseTailMain_;
            }
        }
    }

    // 返回 {singleCoreM, singleCoreN, mSplitAddrOffset, nSplitAddrOffset}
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
        int64_t mSplitIdx = (blockIdx_ % totalTailTile_) % mTailTile_;
        int64_t nSplitIdx = (blockIdx_ % totalTailTile_) / mTailTile_;
        int64_t mSplitAddrOffset = mSplitIdx * singleCoreMSplit;
        int64_t nSplitAddrOffset = nSplitIdx * singleCoreNSplit;
        if (mSplitAddrOffset >= singleCoreM || nSplitAddrOffset >= singleCoreN) {
            return {0, 0, 0, 0};
        }
        singleCoreM = Cmct::Gemm::Min(singleCoreM - mSplitAddrOffset, singleCoreMSplit);
        singleCoreN = Cmct::Gemm::Min(singleCoreN - nSplitAddrOffset, singleCoreNSplit);
        return {singleCoreM, singleCoreN, mSplitAddrOffset, nSplitAddrOffset};
    }

    __aicore__ inline AscendC::Std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> GetLoadBalanceInfo()
    {
        return {static_cast<uint32_t>(mBaseNormCnt_), static_cast<uint32_t>(mBaseTailMain_),
                static_cast<uint32_t>(nBaseNormCnt_), static_cast<uint32_t>(nBaseTailMain_)};
    }

    __aicore__ inline bool GetTileIdx(BlockCoord& blockCoord)
    {
        if (roundIdx_ >= round_) {
            return false;
        }

        int64_t newBlockIdx = (roundIdx_ == round_ - 1) ? blockIdx_ / totalTailTile_ : blockIdx_;
        // batch == 1 时批间核轮转退化为起始核恒为 0，直接按全局 tileIdx 做滑窗映射
        int64_t tileIdx = newBlockIdx + roundIdx_ * blockNum_;
        int64_t rowIdx = tileIdx / nCnt_ / mCoreNum_;
        if (rowIdx < mainRow_) {
            Cmct::Gemm::Get<Cmct::Gemm::MNK_M>(blockCoord) = rowIdx * mCoreNum_ + tileIdx % mCoreNum_;
            Cmct::Gemm::Get<Cmct::Gemm::MNK_N>(blockCoord) = (tileIdx / mCoreNum_) % nCnt_;
        } else {
            rowIdx = mainRow_;
            int64_t tailIdx = tileIdx - mainRow_ * mCoreNum_ * nCnt_;
            Cmct::Gemm::Get<Cmct::Gemm::MNK_M>(blockCoord) = mainRow_ * mCoreNum_ + tailIdx % mTailCoreNum_;
            Cmct::Gemm::Get<Cmct::Gemm::MNK_N>(blockCoord) = (tailIdx / mTailCoreNum_) % nCnt_;
        }
        if ((rowIdx & 1) != 0) {
            Cmct::Gemm::Get<Cmct::Gemm::MNK_N>(blockCoord) =
                nCnt_ - 1 - Cmct::Gemm::Get<Cmct::Gemm::MNK_N>(blockCoord);
        }
        roundIdx_++;
        return true;
    }
};
} // namespace WeightQuantBatchMatmulV2::Arch35
