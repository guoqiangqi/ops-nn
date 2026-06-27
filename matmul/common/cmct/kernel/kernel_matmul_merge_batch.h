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
 * \file kernel_matmul_merge_batch.h
 * \brief
 */

#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "lib/matmul_intf.h"

#include "../utils/common_utils.h"
#include "../utils/layout_utils.h"
#include "../utils/tuple_utils.h"
#include "../utils/coord_utils.h"
#include "../utils/tensor_utils.h"
#include "../utils/status_utils.h"
#include "../block/block_mmad_mergebatch.h"
#include "../block/block_mmad_builder.h"
#include "../block/block_scheduler_utils.h"
#include "../block/block_scheduler_policy.h"
#include "../epilogue/block_epilogue_empty.h"
namespace Cmct {
namespace Gemm {
namespace Kernel {

template <class ProblemShape_, class BlockMmadBuilder_, class BlockEpilogue_, class BlockScheduler_>
class KernelMatMulMergeBatch {
public:
    __aicore__ inline KernelMatMulMergeBatch() {}
    __aicore__ inline ~KernelMatMulMergeBatch() {}

    using BlockMmadBuilder = BlockMmadBuilder_;
    using ProblemShape = ProblemShape_;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue = BlockEpilogue_;

    static constexpr bool transA = BlockMmadBuilder::transA;
    static constexpr bool transB = BlockMmadBuilder::transB;
    const static int16_t AIV_SYNC_AIC_FLAG = 5;
    const static int16_t AIC_SYNC_AIV_FLAG = 8;
    const static int16_t FLAG_ID_MAX = 16;
    const static int16_t COUNT_ID_MAX = 15;
    const static int16_t COUNT_FLAG = 3;
    // schedulerOp
    using BlockSchedulerOp =
        typename Block::BlockSchedulerSelector<ProblemShape, typename BlockMmadBuilder::L1TileShape,
                                               typename BlockMmadBuilder::L0TileShape, BlockScheduler, transA,
                                               transB>::SchedulerOp;
    // mmadOp
    using BlockMmadOp = typename BlockMmadBuilder::BlockMmadOp;
    using BlockMmadArguments = typename BlockMmadBuilder::Arguments;
    using BlockEpilogueArguments = typename BlockEpilogue::Arguments;
    using BlockMmadParams = typename BlockMmadBuilder::Params;
    using BlockEpilogueParams = typename BlockEpilogue::Params;
    // come from cann
    using BlockSchedulerParams = typename BlockSchedulerOp::Params;
    using AType = typename BlockMmadBuilder::AType;
    using BType = typename BlockMmadBuilder::BType;
    using CType = typename BlockMmadBuilder::CType;
    using TupleShape = Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockShape = Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = Coord<int64_t, int64_t, int64_t, int64_t>;

    // GM Tensor
    AscendC::GlobalTensor<AType> aGlobal_;
    AscendC::GlobalTensor<BType> bGlobal_;
    AscendC::GlobalTensor<CType> cGlobal_;
    AscendC::GlobalTensor<CType> x3Global_;
    AscendC::LocalTensor<CType> fusionUbLocal_{
        AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE / sizeof(CType)};
    // Shape
    TupleShape problemShape_{};
    uint64_t m_{0};
    uint64_t n_{0};
    uint64_t k_{0};
    uint64_t b_{0};
    bool x3BatchBroadcast_{false};

    struct Arguments {
        ProblemShape problemShape;
        BlockMmadArguments mmadArgs;
        BlockEpilogueArguments epilogueArgs;
        Arguments() = default;
    };

    struct Params {
        ProblemShape problemShape;
        BlockMmadParams mmadParams;
        BlockEpilogueParams epilogueParams;
        BlockSchedulerParams schParams;
        GM_ADDR x3GmAddr{nullptr};
        bool x3BatchBroadcast{false};
        Params() = default;
    };

    __aicore__ inline static TupleShape ToShapeTuple(ProblemShape const& shape)
    {
        return {shape.m, shape.n, shape.k, shape.b};
    }

    __aicore__ inline void Init(Params const& params)
    {
        problemShape_ = ToShapeTuple(params.problemShape);
        BlockMmadParams blockMmadParams = params.mmadParams;
        m_ = Get<MNK_M>(problemShape_);
        n_ = Get<MNK_N>(problemShape_);
        k_ = Get<MNK_K>(problemShape_);
        b_ = Get<MNK_B>(problemShape_);
        // Init GlobalTensor
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ AType*>(blockMmadParams.aGmAddr));
        bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BType*>(blockMmadParams.bGmAddr));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ CType*>(blockMmadParams.cGmAddr));
        if (params.x3GmAddr != nullptr) {
            x3Global_.SetGlobalBuffer(reinterpret_cast<__gm__ CType*>(params.x3GmAddr));
        }
        x3BatchBroadcast_ = params.x3BatchBroadcast;
    }

    __host_aicore__ static Status CheckShape(ProblemShape const& shape)
    {
        int64_t m = shape.m;
        int64_t n = shape.n;
        int64_t k = shape.k;
        int64_t b = shape.b;
        if (b > INT32_MAX) {
            return Status::batchErrorExcceedsLimit;
        }
        // Check m, n, k overlimit data type
        if (m > INT32_MAX || n > INT32_MAX || k > INT32_MAX) {
            return Status::mnkErrorExceedsLimit;
        }
        // Check matrix size exceeds limit
        if (!transA && k > MATRIX_INNER_DIM_LIMIT_SIZE) { // mk matrix k limit
            return Status::mkErrorMatrixExceedsLimit;
        }

        if (transA && m > MATRIX_INNER_DIM_LIMIT_SIZE) { // km matrix m limit
            return Status::kmErrorMatrixExceedsLimit;
        }
        if (!transB && n > MATRIX_INNER_DIM_LIMIT_SIZE) { // kn matrix n limit
            return Status::knErrorMatrixExceedsLimit;
        }

        if (transB && k > MATRIX_INNER_DIM_LIMIT_SIZE) { // nk matrix k limit
            return Status::nkErrorMatrixExceedsLimit;
        }
        return Status::success;
    }

    __host_aicore__ static Status CanImplement(Arguments const &args)
    {
        // Check shape in kernel
        CHECK_AND_RETURN(CheckShape(args.problemShape));
        // Check mmad args
        CHECK_AND_RETURN(BlockMmadBuilder::CanImplement(args.mmadArgs));

        return Status::success;
    }

    __host_aicore__ static size_t GetWorkspaceSize(ProblemShape shape, int64_t blockNum)
    {
        size_t workSpaceSize = 0;
        // Calculate extra workspace size for mmad
        workSpaceSize += BlockMmadBuilder::GetWorkspaceSize();

        return workSpaceSize;
    }

    __host_aicore__ static Params InitParams(Arguments const &args, GM_ADDR workspace)
    {
        BlockMmadParams mmadParams = BlockMmadBuilder::InitParams(args.mmadArgs);
        // mmad params with epiligue takes workspaceGm as output
        Params params = {args.problemShape, mmadParams, {}};
        return params;
    }

    struct FusionRange {
        int64_t rowBegin{0};
        int64_t rowCount{0};
    };

    struct FusionPrefetchState {
        bool valid{false};
        int64_t curRows{0};
        int64_t curOffset{0};
        int64_t localRowOffset{0};
        int64_t nAlign{0};
        int64_t stageRows{0};
        uint32_t dstStride{0};
    };

    __aicore__ inline FusionRange GetFusionRange(int64_t batchRows) const
    {
        int64_t rowCountAll = batchRows * m_;
        int64_t halfRows = CeilDiv(rowCountAll, AscendC::GetTaskRation());
        int64_t rowBegin = halfRows * AscendC::GetSubBlockIdx();
        int64_t rowCount = rowCountAll > rowBegin ? AscendC::Std::min(halfRows, rowCountAll - rowBegin) : 0;
        return {rowBegin, rowCount};
    }

    __aicore__ inline int64_t GetFusionStageRows(int64_t& nAlign) const
    {
        int64_t alignUnit = static_cast<int64_t>(AscendC::AuxGetC0Size<CType>());
        if (alignUnit <= 0) {
            return 0;
        }
        nAlign = Align(static_cast<uint64_t>(n_), static_cast<uint64_t>(alignUnit));
        if (nAlign <= 0) {
            return 0;
        }
        int64_t ubElems = AscendC::TOTAL_UB_SIZE / sizeof(CType);
        return AscendC::Std::min(ubElems / NUM_TWO / nAlign, static_cast<int64_t>(UINT16_MAX));
    }

    __aicore__ inline void CopyBroadcastX3(AscendC::LocalTensor<CType> x3Local, int64_t curRows, int64_t curOffset,
        int64_t localRowOffset, int64_t nAlign, uint32_t dstStride,
        const AscendC::DataCopyPadExtParams<CType>& padParams)
    {
        if (n_ == 0 || m_ == 0 || nAlign <= 0 || curRows <= 0) {
            return;
        }
        int64_t colOffset = curOffset % n_;
        for (int64_t row = 0; row < curRows;) {
            int64_t rowInBatch = (localRowOffset + row) % m_;
            int64_t segRows = AscendC::Std::min(curRows - row, static_cast<int64_t>(m_) - rowInBatch);
            int64_t x3Offset = rowInBatch * n_ + colOffset;
            AscendC::DataCopyExtParams segmentCopyParams{
                static_cast<uint16_t>(segRows), static_cast<uint32_t>(n_ * sizeof(CType)), 0, dstStride, 0};
            AscendC::DataCopyPad(x3Local[row * nAlign], x3Global_[x3Offset], segmentCopyParams, padParams);
            row += segRows;
        }
    }

    __aicore__ inline void CopyFusionY(AscendC::LocalTensor<CType> yLocal, int64_t curRows, int64_t curOffset,
        int64_t nAlign, uint32_t dstStride, const AscendC::DataCopyPadExtParams<CType>& padParams)
    {
        AscendC::DataCopyExtParams copyParams{
            static_cast<uint16_t>(curRows), static_cast<uint32_t>(n_ * sizeof(CType)), 0, dstStride, 0};
        AscendC::DataCopyPad(yLocal, cGlobal_[curOffset], copyParams, padParams);
    }

    __aicore__ inline void CopyFusionX3(AscendC::LocalTensor<CType> x3Local, int64_t curRows, int64_t curOffset,
        int64_t localRowOffset, int64_t nAlign, uint32_t dstStride,
        const AscendC::DataCopyPadExtParams<CType>& padParams)
    {
        AscendC::DataCopyExtParams copyParams{
            static_cast<uint16_t>(curRows), static_cast<uint32_t>(n_ * sizeof(CType)), 0, dstStride, 0};
        if (!x3BatchBroadcast_) {
            AscendC::DataCopyPad(x3Local, x3Global_[curOffset], copyParams, padParams);
        } else {
            CopyBroadcastX3(x3Local, curRows, curOffset, localRowOffset, nAlign, dstStride, padParams);
        }
    }

    __aicore__ inline void CopyFusionInputs(AscendC::LocalTensor<CType> yLocal,
        AscendC::LocalTensor<CType> x3Local, int64_t curRows, int64_t curOffset, int64_t localRowOffset,
        int64_t nAlign, uint32_t dstStride, const AscendC::DataCopyPadExtParams<CType>& padParams)
    {
        CopyFusionY(yLocal, curRows, curOffset, nAlign, dstStride, padParams);
        CopyFusionX3(x3Local, curRows, curOffset, localRowOffset, nAlign, dstStride, padParams);
    }

    __aicore__ inline FusionPrefetchState PrefetchFusionX3(int64_t offsetC, int64_t batchRows)
    {
        FusionPrefetchState state{};
        if (x3BatchBroadcast_) {
            return state;
        }
        FusionRange range = GetFusionRange(batchRows);
        if (range.rowCount <= 0) {
            return state;
        }
        int64_t nAlign = 0;
        int64_t stageRows = GetFusionStageRows(nAlign);
        if (stageRows <= 0) {
            return state;
        }

        AscendC::DataCopyPadExtParams<CType> padParams{false, 0, 0, 0};
        uint32_t dstStride = static_cast<uint32_t>((nAlign - n_) * sizeof(CType) / UB_ALIGN_SIZE);
        int64_t curRows = AscendC::Std::min(stageRows, range.rowCount);
        int64_t curOffset = offsetC + range.rowBegin * n_;
        AscendC::LocalTensor<CType> x3Local = fusionUbLocal_[stageRows * nAlign];
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
        CopyFusionX3(x3Local, curRows, curOffset, range.rowBegin, nAlign, dstStride, padParams);

        state.valid = true;
        state.curRows = curRows;
        state.curOffset = curOffset;
        state.localRowOffset = range.rowBegin;
        state.nAlign = nAlign;
        state.stageRows = stageRows;
        state.dstStride = dstStride;
        return state;
    }

    __aicore__ inline void ApplyFusionAndCopyOut(
        AscendC::LocalTensor<CType> yLocal, AscendC::LocalTensor<CType> x3Local, int64_t curCount,
        int64_t curRows, int64_t curOffset, uint32_t dstStride)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
        if constexpr (BlockMmadOp::DispatchPolicy::enableAdd) {
            AscendC::Add(yLocal, yLocal, x3Local, curCount);
        } else {
            AscendC::Mul(yLocal, yLocal, x3Local, curCount);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
        AscendC::DataCopyExtParams outParams{
            static_cast<uint16_t>(curRows), static_cast<uint32_t>(n_ * sizeof(CType)), dstStride, 0, 0};
        AscendC::DataCopyPad<CType>(cGlobal_[curOffset], yLocal, outParams);
    }

    __aicore__ inline void RunFusion(int64_t offsetC, int64_t batchRows, FusionPrefetchState const& prefetchState)
    {
        FusionRange range = GetFusionRange(batchRows);
        if (range.rowCount <= 0) {
            return;
        }
        int64_t nAlign = 0;
        int64_t stageRows = GetFusionStageRows(nAlign);
        if (stageRows <= 0) {
            return;
        }

        AscendC::LocalTensor<CType> yLocal = fusionUbLocal_;
        AscendC::LocalTensor<CType> x3Local = fusionUbLocal_[stageRows * nAlign];
        AscendC::DataCopyPadExtParams<CType> padParams{false, 0, 0, 0};
        uint32_t dstStride = static_cast<uint32_t>((nAlign - n_) * sizeof(CType) / UB_ALIGN_SIZE);
        int64_t offset = offsetC + range.rowBegin * n_;
        for (int64_t rowOffset = 0; rowOffset < range.rowCount; rowOffset += stageRows) {
            int64_t curRows = AscendC::Std::min(stageRows, range.rowCount - rowOffset);
            int64_t curOffset = offset + rowOffset * n_;
            if (rowOffset > 0) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(0);
            }
            bool usePrefetch = prefetchState.valid && rowOffset == 0 && prefetchState.curRows == curRows &&
                prefetchState.curOffset == curOffset && prefetchState.localRowOffset == range.rowBegin &&
                prefetchState.nAlign == nAlign && prefetchState.stageRows == stageRows &&
                prefetchState.dstStride == dstStride;
            if (usePrefetch) {
                CopyFusionY(yLocal, curRows, curOffset, nAlign, dstStride, padParams);
            } else {
                CopyFusionInputs(yLocal, x3Local, curRows, curOffset, range.rowBegin + rowOffset, nAlign, dstStride,
                    padParams);
            }
            ApplyFusionAndCopyOut(yLocal, x3Local, curRows * nAlign, curRows, curOffset, dstStride);
        }
    }

    __aicore__ inline void ApplyCacheHint(BlockSchedulerOp& bs)
    {
        if (bs.GetBL2CacheDisable()) {
            bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        if (bs.GetAL2CacheDisable()) {
            aGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
    }

    __aicore__ inline void WaitAivDone(int64_t count, bool enableCVSync)
    {
        if (enableCVSync) {
            int64_t countId = count / COUNT_ID_MAX % COUNT_FLAG;
            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + countId);
            AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + countId + FLAG_ID_MAX);
        }
    }

    __aicore__ inline void SetHf32Mode(BlockSchedulerOp& bs, bool enable)
    {
        if ASCEND_IS_AIC {
            if (bs.GetHf32Flag()) {
                AscendC::SetHF32Mode(enable ? 1 : 0);
                if (enable) {
                    AscendC::SetHF32TransMode(1);
                }
            }
        }
    }

    template <class BlockMmadOp_>
    __aicore__ inline void RunTiles(BlockMmadOp_& blockMmadOp, BlockSchedulerOp& bs,
        int64_t curBlockIdx, int64_t blockNum, int64_t tileNum)
    {
        constexpr bool enableFusion = BlockMmadOp::DispatchPolicy::enableAdd || BlockMmadOp::DispatchPolicy::enableMul;
        int64_t count = 0;
        bool enableCVSync = false;
        for (int64_t tileIdx = curBlockIdx; tileIdx < tileNum; tileIdx += blockNum) {
            auto blockShape = bs.GetBlockShape(tileIdx);
            auto blockCoord = bs.GetBlockCoord(tileIdx);
            auto blockOffset = GetOffsetIterBatch(blockCoord, problemShape_, aGlobal_, bGlobal_, cGlobal_);
            int64_t offsetA = Get<0>(blockOffset);
            int64_t offsetB = Get<1>(blockOffset);
            int64_t offsetC = Get<2>(blockOffset);
            if ASCEND_IS_AIC {
                if constexpr (enableFusion) {
                    if (enableCVSync) {
                        int64_t countId = count / COUNT_ID_MAX % COUNT_FLAG;
                        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + countId);
                        AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + countId + FLAG_ID_MAX);
                    }
                }
                blockMmadOp(cGlobal_[offsetC], aGlobal_[offsetA], bGlobal_[offsetB], Get<3>(blockShape));
                if constexpr (enableFusion) {
                    enableCVSync = true;
                    count++;
                    int64_t countId = count / COUNT_ID_MAX % COUNT_FLAG;
                    AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIC_SYNC_AIV_FLAG + countId);
                    AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIC_SYNC_AIV_FLAG + countId + FLAG_ID_MAX);
                }
            }
            if constexpr (enableFusion) {
                if ASCEND_IS_AIV {
                    count++;
                    int64_t countId = count / COUNT_ID_MAX % COUNT_FLAG;
                    FusionPrefetchState prefetchState = PrefetchFusionX3(offsetC, Get<3>(blockShape));
                    AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE2>(AIC_SYNC_AIV_FLAG + countId);
                    RunFusion(offsetC, Get<3>(blockShape), prefetchState);
                    AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + countId);
                }
            }
        }
        if ASCEND_IS_AIC {
            if constexpr (enableFusion) {
                WaitAivDone(count, enableCVSync);
            }
        }
    }

    __aicore__ inline void operator()(Params const& params)
    {
        // Instantiate mmadOp
        BlockMmadOp blockMmadOp;
        // BlockEpilogue epilogueOp;
        // Get hardware block index.
        int64_t curBlockIdx = AscendC::GetBlockIdx();
        // Get runtime block count.
        int64_t blockNum = AscendC::GetBlockNum();
        // Init
        Init(params);
        constexpr bool enableFusion = BlockMmadOp::DispatchPolicy::enableAdd || BlockMmadOp::DispatchPolicy::enableMul;
        if constexpr (!enableFusion) {
            if ASCEND_IS_AIV {
                return;
            }
        }
        if ASCEND_IS_AIV {
            curBlockIdx /= AscendC::GetTaskRation();
        }
        BlockSchedulerOp bs(params.problemShape, blockNum, params.schParams);
        ApplyCacheHint(bs);
        // Split batch axis.
        int64_t tileNum = bs.GetTileNum();
        TupleShape tileL1 = bs.GetTileL1Shape();
        TupleShape tileL0 = bs.GetTileL0Shape();
        TupleShape iterBatchTuple = bs.GetIterBatchTuple();
        int64_t realBlockNum = bs.GetBlockNum(params.problemShape, blockNum);
        if (curBlockIdx >= realBlockNum) {
            return;
        }
        blockMmadOp.Init(problemShape_, iterBatchTuple, tileL1, tileL0);
        SetHf32Mode(bs, true);
        RunTiles(blockMmadOp, bs, curBlockIdx, blockNum, tileNum);
        SetHf32Mode(bs, false);
    }
};

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct

