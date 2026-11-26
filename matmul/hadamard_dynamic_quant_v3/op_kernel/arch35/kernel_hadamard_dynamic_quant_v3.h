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
 * \file kernel_hadamard_dynamic_quant_v3.h
 * \brief HadamardDynamicQuantV3 kernel：支持宽tile（单tile合并NGROUP个Hadamard块），
 *        减少tile数量与跨核同步次数，加宽A读/ y写条带。
 */

#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "lib/matmul_intf.h"

#include "cmct/utils/common_utils.h"
#include "cmct/utils/layout_utils.h"
#include "cmct/utils/tuple_utils.h"
#include "cmct/utils/coord_utils.h"
#include "cmct/utils/tensor_utils.h"
#include "cmct/utils/status_utils.h"
#include "cmct/block/block_scheduler_utils.h"
#include "cmct/block/block_scheduler_policy.h"

#ifndef FLOAT_OVERFLOW_MODE_CTRL
#define FLOAT_OVERFLOW_MODE_CTRL 60
#endif

namespace Cmct {
namespace Gemm {
namespace Kernel {

__aicore__ inline uint64_t GetHdqV3BlockIdx()
{
    if ASCEND_IS_AIV {
        return AscendC::GetBlockIdx() / AscendC::GetTaskRation();
    }
    return AscendC::GetBlockIdx();
}

template <class ProblemShape_, class KernelConfig_, class BlockEpilogue_, class BlockScheduler_>
class KernelHadamardDynamicQuantV3 {
public:
    using KernelConfig = KernelConfig_;
    using ProblemShape = ProblemShape_;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue = BlockEpilogue_;

    static constexpr bool transA = false;
    static constexpr bool transB = false;

    using BlockSchedulerOp = typename Block::BlockSchedulerSelector<
        ProblemShape, typename KernelConfig::L1TileShape, typename KernelConfig::L0TileShape, BlockScheduler,
        transA, transB>::SchedulerOp;
    using BlockMmadOp = typename KernelConfig::BlockMmadOp;
    using BlockMmadParams = typename KernelConfig::Params;
    using BlockEpilogueParams = typename BlockEpilogue::Params;
    using BlockSchedulerParams = typename BlockSchedulerOp::Params;

    using AType = typename KernelConfig::AType;
    using CType = typename KernelConfig::CType;
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using TupleL1L0Shape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;

    AscendC::GlobalTensor<AType> aGlobal_;
    AscendC::GlobalTensor<AType> rotGlobal_;

    TupleShape problemShape_{};
    uint64_t m_{0};
    uint64_t n_{0};
    uint64_t k_{0};
    uint64_t b_{0};
    uint32_t nGroup_{1};

    struct Arguments {
        ProblemShape problemShape;
        BlockMmadParams mmadArgs;
        BlockEpilogueParams epilogueArgs;
        Arguments() = default;
    };

    struct Params {
        ProblemShape problemShape;
        BlockMmadParams mmadParams;
        BlockEpilogueParams epilogueParams;
        BlockSchedulerParams schParams;
        Params() = default;
    };

    __aicore__ inline static TupleShape ToShapeTuple(const ProblemShape& shape)
    {
        return {shape.m, shape.n, shape.k, shape.b};
    }

    __aicore__ inline void Init(Params const& params)
    {
        problemShape_ = ToShapeTuple(params.problemShape);
        BlockMmadParams blockMmadParams_ = params.mmadParams;
        m_ = Get<MNK_M>(problemShape_);
        n_ = Get<MNK_N>(problemShape_);
        k_ = Get<MNK_K>(problemShape_);
        b_ = Get<MNK_B>(problemShape_);
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ AType*>(blockMmadParams_.aGmAddr));
        rotGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ AType*>(blockMmadParams_.bGmAddr));

        // 禁用 L2 cache，避免重复读取时命中 L2 导致性能测试失真
        aGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        nGroup_ = 1;
        if (params.schParams.tilingData != nullptr && params.schParams.tilingData->nGroup > 1 &&
            params.schParams.tilingData->K > 0) {
            nGroup_ = params.schParams.tilingData->nL1 / params.schParams.tilingData->K;
        }
    }

    __aicore__ inline void Run(const Params& params)
    {
        int64_t curBlockIdx = GetHdqV3BlockIdx();
        int64_t blockNum = AscendC::GetBlockNum();
        if (blockNum <= 0) {
            return;
        }
        Init(params);

        BlockSchedulerOp bs(params.problemShape, blockNum, params.schParams);
        int64_t realBlockNum = bs.GetBlockNum(blockNum);
        if (curBlockIdx >= realBlockNum) {
            return;
        }

        BlockMmadOp blockMmadOp;
        BlockEpilogue epilogueOp;
        if ASCEND_IS_AIC {
            blockMmadOp.Init(problemShape_, bs.GetTileL1Shape(), bs.GetTileL0Shape());
            // nGroup<=2 时Hadamard可全部常驻L0B（2*32KB），避免每个tile从L1重复读
            blockMmadOp.SetBResident(nGroup_ <= 2);
        }
        int64_t oriOverflowMode = GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
        if ASCEND_IS_AIV {
            SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
            epilogueOp.Init(params.epilogueParams, problemShape_, bfloat16_t(0.0f), false, bs.GetAxis(),
                            bs.GetRoundMode(), bs.GetScaleAlg(), bs.GetDstTypeMax(), bs.GetInvDstTypeMax());
        }

        auto ubLocal = epilogueOp.GetTensor();
        // 连续分块调度：每核领取连续 tile 区间，B 仅在跨 Hadamard 组时重载
        const int64_t myTileNum = bs.GetMyTileNum(curBlockIdx, blockNum);
        if (myTileNum <= 0) {
            return;
        }
        if ASCEND_IS_AIC {
            // 预取第0个tile（不等待完成，进入循环后与第0个tile的compute流水）
            int64_t firstIdx = bs.GetMyTileIdx(curBlockIdx, blockNum, 0);
            TupleL1L0Shape firstShape = bs.GetBlockShape(firstIdx);
            blockMmadOp.LoadTile(0, aGlobal_[bs.GetOffset(firstIdx) * k_], rotGlobal_[bs.GetRotOffset(firstIdx)],
                                 firstShape, true);
        }
        int64_t prevRotOffset = bs.GetRotOffset(bs.GetMyTileIdx(curBlockIdx, blockNum, 0));
        for (int64_t n = 0; n < myTileNum; ++n) {
            int64_t tileIdx = bs.GetMyTileIdx(curBlockIdx, blockNum, n);
            TupleL1L0Shape blockShape = bs.GetBlockShape(tileIdx);
            int64_t offset = bs.GetOffset(tileIdx);
            int64_t rotOffset = bs.GetRotOffset(tileIdx);
            int64_t blkM = Get<MNK_M>(blockShape);
            bool reloadB = (n == 0) || (rotOffset != prevRotOffset);
            uint64_t buf = static_cast<uint64_t>(n) & 0x1;
            if ASCEND_IS_AIC {
                // 跨tile预取下一个tile的A：与当前tile的cube/接力epilogue并行
                if (n + 1 < myTileNum) {
                    int64_t nextIdx = bs.GetMyTileIdx(curBlockIdx, blockNum, n + 1);
                    TupleL1L0Shape nextShape = bs.GetBlockShape(nextIdx);
                    int64_t nextRotOffset = bs.GetRotOffset(nextIdx);
                    blockMmadOp.LoadTile(buf ^ 0x1, aGlobal_[bs.GetOffset(nextIdx) * k_], rotGlobal_[nextRotOffset],
                                         nextShape, nextRotOffset != rotOffset);
                }
                // AIC领先一个tile：只等上上个tile的epilogue（UB为两槽，槽位与tile奇偶绑定）
                if (n >= 2) {
                    CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(
                        (n & 1) == 0 ? SYNC_AIV_AIC_FLAG : SYNC_AIV_AIC_FLAG + FLAG_ID_MAX);
                }
                blockMmadOp.ComputeTile(ubLocal, buf, blockShape, reloadB);
                CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>((n & 1) == 0 ? SYNC_AIC_AIV_FLAG :
                                                                              SYNC_AIC_AIV_FLAG + FLAG_ID_MAX);
            }
            prevRotOffset = rotOffset;
            if ASCEND_IS_AIV {
                if ((n & 1) == AscendC::GetSubBlockIdx()) {
                    CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_V>(SYNC_AIC_AIV_FLAG);
                    if constexpr (BlockEpilogue::WIDE_TILE) {
                        // 宽tile：offset为K单位线性下标，换算成行/列起始
                        uint64_t rowOffset = static_cast<uint64_t>(offset) / b_;
                        uint64_t colOffset = static_cast<uint64_t>(offset % b_) * k_;
                        epilogueOp.QuantWide(rowOffset, colOffset, blkM, static_cast<int64_t>(nGroup_ * k_));
                    } else {
                        epilogueOp(static_cast<uint64_t>(offset), blkM, static_cast<int64_t>(k_));
                    }
                    if (n + 1 < myTileNum) {
                        CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(SYNC_AIV_AIC_FLAG);
                    }
                }
            }
        }

        if ASCEND_IS_AIV {
            SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
        }
    }

    __aicore__ inline void operator()(const Params& params) { Run(params); }
};

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct
