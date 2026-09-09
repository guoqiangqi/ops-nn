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
 * \file quant_batch_matmul_swiglu_mx_kernel.h
 * \brief QBMM + standard SwiGLU + MXFP8 quant TensorAPI kernel.
 *
 * The scheduler works on H=N/2.  BlockMmad receives the left H columns and
 * CopyConcatGM2L1 fetches the matching right H columns into the same L1 B and
 * scale-B buffers.  Consequently one MMAD produces [act, gate] contiguously
 * in L0C/UB, which is the layout consumed by BlockEpilogueSwigluMxQuant.
 */
#pragma once

#include "blaze/gemm/utils/common_utils.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "tensor_api/tensor.h"

namespace QBMMActivationQuant {
namespace Kernel {

template <class ProblemShape_, class BlockMmad_, class BlockEpilogue_, class BlockScheduler_>
class QuantBatchMatmulSwiGluMxKernel {
public:
    using ProblemShape = ProblemShape_;
    using BlockMmad = BlockMmad_;
    using BlockEpilogue = BlockEpilogue_;
    using BlockScheduler = BlockScheduler_;
    using AType = typename BlockMmad::AType;
    using BType = typename BlockMmad::BType;
    using CType = typename BlockMmad::CType;
    using LayoutA = typename BlockMmad::LayoutA;
    using LayoutB = typename BlockMmad::LayoutB;
    using LayoutC = typename BlockMmad::LayoutC;
    using BlockMmadParams = typename BlockMmad::Params;
    using BlockMmadInitParams = typename BlockMmad::MmadParams;
    using L1Params = typename BlockMmad::L1Params;
    using BlockEpilogueParams = typename BlockEpilogue::Params;
    using BlockShape = typename BlockMmad::BlockShape;
    using BlockCoord = typename BlockScheduler::BlockCoord;
    using BlockSchedulerParams = typename BlockScheduler::Params;
    using EpilogueProblemShape = typename BlockEpilogue::ProblemShape;
    using EpilogueBlockShape = typename BlockEpilogue::BlockShape;
    using EpilogueOutputOffsets = typename BlockEpilogue::OutputOffsets;

    static_assert(Blaze::Gemm::IsFp8<AType>() && Blaze::Gemm::IsFp8<BType>(),
                  "QBMM SwiGLU MX only supports MXFP8 inputs.");
    static_assert(AscendC::Std::is_same_v<LayoutA, AscendC::Te::NDExtLayoutPtn>,
                  "QBMM SwiGLU MX only supports transpose_x1=false.");
    static_assert(AscendC::Std::is_one_of_v<LayoutB, AscendC::Te::NDExtLayoutPtn, AscendC::Te::DNExtLayoutPtn>,
                  "QBMM SwiGLU MX only supports ND x2.");
    static_assert(AscendC::IsSameType<CType, typename BlockEpilogue::DataTypeIn>::value,
                  "MMAD UB output type must match SwiGLU epilogue input type.");

    struct QBMMTiling {
        uint32_t batchA1; uint32_t batchA2; uint32_t batchA3; uint32_t batchA4;
        uint32_t batchB1; uint32_t batchB2; uint32_t batchB3; uint32_t batchB4;
        uint32_t batchC1; uint32_t batchC2; uint32_t batchC3; uint32_t batchC4;
        uint32_t biasThreeDim;
        uint32_t baseM;
        uint32_t baseN; // Full pre-SwiGLU N. It is 128-aligned in tiling.
        uint32_t baseK;
        uint32_t isBias;
        uint32_t dbL0C;
    };

    struct Params {
        ProblemShape problemShape; // N is the full, pre-SwiGLU N.
        BlockMmadParams mmadParams;
        BlockEpilogueParams epilogueParams;
        L1Params l1Params;
        BlockSchedulerParams schParams;
        QBMMTiling qbmmParams;
    };

    __aicore__ inline void operator()(const Params& params) { Run(params); }

private:
    static constexpr bool TRANS_B = Blaze::Gemm::IsTrans<LayoutB>::value;
    static constexpr int64_t INPUT_C0_SIZE = Blaze::Gemm::C0_SIZE_B8;
    static constexpr uint8_t SYNC_MODE = 4;
    static constexpr uint16_t AIC_TO_AIV_FLAG = 4;
    static constexpr uint16_t AIV_TO_AIC_FLAG = 6;
    static constexpr uint16_t FLAG_ID_MAX = 16;

    using MakeLayoutA = AscendC::Te::FrameLayoutFormat<LayoutA, AscendC::Std::Int<INPUT_C0_SIZE>>;
    using MakeLayoutB = AscendC::Te::FrameLayoutFormat<LayoutB, AscendC::Std::Int<INPUT_C0_SIZE>>;
    using MakeLayoutScaleA = AscendC::Te::FrameLayoutFormat<AscendC::Te::ScaleANDLayoutPtn,
                                                             AscendC::Std::Int<Blaze::Gemm::SCALE_C0>>;
    using MakeLayoutScaleB = AscendC::Std::conditional_t<
        TRANS_B, AscendC::Te::FrameLayoutFormat<AscendC::Te::ScaleBDNLayoutPtn, AscendC::Std::Int<Blaze::Gemm::SCALE_C0>>,
        AscendC::Te::FrameLayoutFormat<AscendC::Te::ScaleBNDLayoutPtn, AscendC::Std::Int<Blaze::Gemm::SCALE_C0>>>;

    struct BatchStrideInfo {
        uint64_t aStride; uint64_t bStride; uint64_t scaleAStride; uint64_t scaleBStride;
        uint64_t batchC2C3C4; uint64_t batchB2B3B4; uint64_t batchA2A3A4;
        uint32_t multiA1C1; uint32_t multiA2C2; uint32_t multiA3C3; uint32_t multiA4C4;
        uint32_t multiB1C1; uint32_t multiB2C2; uint32_t multiB3C3; uint32_t multiB4C4;
    };

    __aicore__ inline void SyncAicToAiv()
    {
        if ASCEND_IS_AIC {
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(AIC_TO_AIV_FLAG);
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_FIX>(AIC_TO_AIV_FLAG + FLAG_ID_MAX);
        }
    }
    __aicore__ inline void WaitForAic()
    {
        if ASCEND_IS_AIV { AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(AIC_TO_AIV_FLAG); }
    }
    __aicore__ inline void SyncAivToAic()
    {
        if ASCEND_IS_AIV { AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_V>(AIV_TO_AIC_FLAG); }
    }
    __aicore__ inline void WaitForAiv()
    {
        if ASCEND_IS_AIC {
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(AIV_TO_AIC_FLAG);
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_FIX>(AIV_TO_AIC_FLAG + FLAG_ID_MAX);
        }
    }

    __aicore__ inline void Run(const Params& params)
    {
        const int64_t fullM = AscendC::Te::Get<Blaze::Gemm::MNK_M>(params.problemShape);
        const int64_t fullN = AscendC::Te::Get<Blaze::Gemm::MNK_N>(params.problemShape);
        const int64_t fullK = AscendC::Te::Get<Blaze::Gemm::MNK_K>(params.problemShape);
        const int64_t batch = AscendC::Te::Get<Blaze::Gemm::MNK_B>(params.problemShape);
        // N must be even; host/tiling validates this before reaching the kernel.
        const ProblemShape swigluShape{fullM, fullN >> 1, fullK, batch};
        InitAddr(params);

        // The lib tiler chooses full-N baseN aligned to 128.  Scheduler/MMAD
        // operates on H=baseN/2, then BlockMmad concatenates it back to full N.
        BlockSchedulerParams schedulerParams = params.schParams;
        schedulerParams.baseN = static_cast<int64_t>(params.qbmmParams.baseN >> 1);
        // N-tail splitting can generate an odd H. Keep the tail as one tile;
        // the epilogue handles its masked/64B-padded vector tail.
        schedulerParams.nTailTile = 1;
        schedulerParams.nBaseTailSplitCnt = 1;
        schedulerParams.nTailMain = 0;
        BlockScheduler scheduler(swigluShape, schedulerParams);

        const BlockShape l0Shape{static_cast<int64_t>(params.qbmmParams.baseM),
                                 static_cast<int64_t>(params.qbmmParams.baseN >> 1),
                                 static_cast<int64_t>(params.qbmmParams.baseK), 0};
        if ASCEND_IS_AIC {
            BlockMmadInitParams initParams{l0Shape, params.l1Params, false,
                                           params.qbmmParams.dbL0C == Blaze::Gemm::DOUBLE_BUFFER_COUNT};
            mmadOp_.Init(params.problemShape, initParams);
        }
        epilogueOp_.Init(params.epilogueParams);
        epilogueOp_.UpdateNextProblem(EpilogueProblemShape{fullM, fullN >> 1, fullK});
        epilogueOp_.UpdateGlobalAddr(EpilogueOutputOffsets{0, 0});

        if (batch == 1) {
            ProcessOneBatch(params, scheduler, 0, true);
        } else {
            ProcessBatches(params, scheduler);
        }
        if ASCEND_IS_AIC { if (hasPreviousTile_) { WaitForAiv(); } }
    }

    __aicore__ inline void InitAddr(const Params& params)
    {
        aAddr_ = reinterpret_cast<__gm__ AType*>(params.mmadParams.aGmAddr);
        bAddr_ = reinterpret_cast<__gm__ BType*>(params.mmadParams.bGmAddr);
        scaleAAddr_ = reinterpret_cast<__gm__ AscendC::fp8_e8m0_t*>(params.mmadParams.scaleAGmAddr);
        scaleBAddr_ = reinterpret_cast<__gm__ AscendC::fp8_e8m0_t*>(params.mmadParams.scaleBGmAddr);
    }

    __aicore__ inline BatchStrideInfo GetBatchStrides(const Params& params)
    {
        const auto& q = params.qbmmParams;
        const uint64_t m = AscendC::Te::Get<Blaze::Gemm::MNK_M>(params.problemShape);
        const uint64_t n = AscendC::Te::Get<Blaze::Gemm::MNK_N>(params.problemShape);
        const uint64_t k = AscendC::Te::Get<Blaze::Gemm::MNK_K>(params.problemShape);
        const uint64_t scaleK = Blaze::Gemm::CeilDiv(k, static_cast<uint64_t>(Blaze::Gemm::MXFP_DIVISOR_SIZE)) *
                                Blaze::Gemm::MXFP_MULTI_BASE_SIZE;
        return {m * k, n * k, m * scaleK, n * scaleK,
                q.batchC2 * static_cast<uint64_t>(q.batchC3) * q.batchC4,
                q.batchB2 * static_cast<uint64_t>(q.batchB3) * q.batchB4,
                q.batchA2 * static_cast<uint64_t>(q.batchA3) * q.batchA4,
                q.batchA1 / q.batchC1, q.batchA2 / q.batchC2, q.batchA3 / q.batchC3, q.batchA4 / q.batchC4,
                q.batchB1 / q.batchC1, q.batchB2 / q.batchC2, q.batchB3 / q.batchC3, q.batchB4 / q.batchC4};
    }

    __aicore__ inline void ProcessBatches(const Params& params, BlockScheduler& scheduler)
    {
        const auto& q = params.qbmmParams;
        const BatchStrideInfo info = GetBatchStrides(params);
        const uint64_t totalBatch = AscendC::Te::Get<Blaze::Gemm::MNK_B>(params.problemShape);
        uint64_t c1 = 0, a1 = 0, b1 = 0, currentBatch = 1;
        for (uint64_t i1 = 0; i1 < q.batchC1; ++i1) {
            uint64_t c2 = c1, a2 = a1, b2 = b1;
            for (uint64_t i2 = 0; i2 < q.batchC2; ++i2) {
                uint64_t c3 = c2, a3 = a2, b3 = b2;
                for (uint64_t i3 = 0; i3 < q.batchC3; ++i3) {
                    for (uint64_t i4 = 0; i4 < q.batchC4; ++i4) {
                        SetBatchOffset(params, info, c3 + i4, a3 + i4 * info.multiA4C4,
                                       b3 + i4 * info.multiB4C4);
                        ProcessOneBatch(params, scheduler, totalBatch - currentBatch, false);
                        ++currentBatch;
                    }
                    c3 += q.batchC4; a3 += q.batchA4 * info.multiA3C3; b3 += q.batchB4 * info.multiB3C3;
                }
                c2 += info.batchC2C3C4; a2 += info.batchA2A3A4 * info.multiA2C2; b2 += info.batchB2B3B4 * info.multiB2C2;
            }
            c1 += info.batchC2C3C4; a1 += info.batchA2A3A4 * info.multiA1C1; b1 += info.batchB2B3B4 * info.multiB1C1;
        }
    }

    __aicore__ inline void SetBatchOffset(const Params& params, const BatchStrideInfo& info,
                                          uint64_t batchC, uint64_t batchA, uint64_t batchB)
    {
        InitAddr(params);
        aAddr_ += batchA * info.aStride;
        bAddr_ += batchB * info.bStride;
        scaleAAddr_ += batchA * info.scaleAStride;
        scaleBAddr_ += batchB * info.scaleBStride;
        const int64_t m = AscendC::Te::Get<Blaze::Gemm::MNK_M>(params.problemShape);
        const int64_t h = AscendC::Te::Get<Blaze::Gemm::MNK_N>(params.problemShape) >> 1;
        const int64_t scaleH = Blaze::Gemm::CeilDiv(h, static_cast<int64_t>(Blaze::Gemm::MXFP_DIVISOR_SIZE)) *
                               Blaze::Gemm::MXFP_MULTI_BASE_SIZE;
        epilogueOp_.UpdateGlobalAddr(EpilogueOutputOffsets{static_cast<int64_t>(batchC) * m * h,
                                                            static_cast<int64_t>(batchC) * m * scaleH});
    }

    __aicore__ inline void ProcessOneBatch(const Params& params, BlockScheduler& scheduler,
                                           uint64_t restBatch, bool isTailRound)
    {
        (void)restBatch;
        (void)isTailRound;
        const int64_t m = AscendC::Te::Get<Blaze::Gemm::MNK_M>(params.problemShape);
        const int64_t n = AscendC::Te::Get<Blaze::Gemm::MNK_N>(params.problemShape);
        const int64_t k = AscendC::Te::Get<Blaze::Gemm::MNK_K>(params.problemShape);
        const int64_t h = n >> 1;
        const int64_t scaleK = Blaze::Gemm::CeilDiv(k, static_cast<int64_t>(Blaze::Gemm::MXFP_DIVISOR_SIZE)) *
                               Blaze::Gemm::MXFP_MULTI_BASE_SIZE;
        auto gmA = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(aAddr_), MakeLayoutA{}(m, k));
        auto gmB = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(bAddr_), MakeLayoutB{}(k, n));
        auto gmScaleA = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(scaleAAddr_),
                                                MakeLayoutScaleA{}(m, scaleK));
        auto gmScaleB = AscendC::Te::MakeTensor(AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(scaleBAddr_),
                                                MakeLayoutScaleB{}(scaleK, n));
        BlockCoord coord;
        int64_t mPos = 0, hPos = 0;
        while (scheduler.GetTileIdx(coord)) {
            const BlockShape shape = scheduler.template GetBlockShape<Blaze::Gemm::QuantMode::MX_PERGROUP_MODE,
                                                                        Blaze::Gemm::QuantMode::MX_PERGROUP_MODE,
                                                                        false, 1>(coord);
            const int64_t blockM = AscendC::Te::Get<Blaze::Gemm::MNK_M>(shape);
            const int64_t blockH = AscendC::Te::Get<Blaze::Gemm::MNK_N>(shape);
            if (blockM <= 0 || blockH <= 0) { continue; }
            scheduler.GetTileCoord(coord, mPos, hPos);
            auto blockA = gmA.Slice(AscendC::Te::MakeCoord(mPos, 0), AscendC::Te::MakeShape(blockM, k));
            auto blockScaleA = gmScaleA.Slice(AscendC::Te::MakeCoord(mPos, 0), AscendC::Te::MakeShape(blockM, scaleK));
            auto blockBLeft = gmB.Slice(AscendC::Te::MakeCoord(0, hPos), AscendC::Te::MakeShape(k, blockH));
            auto blockScaleBLeft = gmScaleB.Slice(AscendC::Te::MakeCoord(0, hPos),
                                                   AscendC::Te::MakeShape(scaleK, blockH));
            if ASCEND_IS_AIC {
                if (hasPreviousTile_) { WaitForAiv(); }
                auto ubOut = epilogueOp_.GetConcatL0c2UbTensor(blockM, blockH);
                mmadOp_(blockA, blockBLeft, blockScaleA, blockScaleBLeft, ubOut, shape);
                SyncAicToAiv();
            }
            hasPreviousTile_ = true;
            if ASCEND_IS_AIV {
                WaitForAic();
                epilogueOp_(EpilogueBlockShape{blockM, blockH, 0, 0}, EpilogueOutputOffsets{mPos * h + hPos,
                    static_cast<int64_t>(mPos * (Blaze::Gemm::CeilDiv(h, static_cast<int64_t>(Blaze::Gemm::MXFP_DIVISOR_SIZE)) *
                            Blaze::Gemm::MXFP_MULTI_BASE_SIZE) +
                    (hPos / static_cast<int64_t>(Blaze::Gemm::MXFP_DIVISOR_SIZE)) *
                            Blaze::Gemm::MXFP_MULTI_BASE_SIZE)});
                SyncAivToAic();
            }
        }
        scheduler.UpdateNextBatchBlockRoundParams();
    }

    BlockMmad mmadOp_;
    BlockEpilogue epilogueOp_;
    __gm__ AType* aAddr_{nullptr};
    __gm__ BType* bAddr_{nullptr};
    __gm__ AscendC::fp8_e8m0_t* scaleAAddr_{nullptr};
    __gm__ AscendC::fp8_e8m0_t* scaleBAddr_{nullptr};
    bool hasPreviousTile_{false};
};

} // namespace Kernel
} // namespace QBMMActivationQuant
