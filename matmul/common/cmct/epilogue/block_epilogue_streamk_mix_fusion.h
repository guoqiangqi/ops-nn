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
 * \file block_epilogue_streamk_mix_fusion.h
 * \brief BlockEpilogue for StreamK Mix (pure DP) path with FusionOp (Add/Mul).
 *        The AIC cube fixpipes the L0C result (already converted to MmOutType) into a
 *        shared UB slot. This epilogue, on AIV, reads x3 from GM, does Add/Mul in UB,
 *        then writes the fused result to GM. No workspace GM transit for DP tiles.
 *
 *        Precision modes (mirrors block_epilogue_streamk_fusion.h RunFusion dispatch):
 *        - INNER_PRECISE == 1 (NormalPrecision): MmOutType == OutType (half/bf16).
 *          cube fixpipes half into UB; add/mul in half domain; write half to GM.
 *        - INNER_PRECISE == 0 (HighPrecision): MmOutType == float, OutType == half/bf16.
 *          cube fixpipes float into UB; cast x3(half)->float; add/mul in float domain;
 *          cast float->half (RINT); write half to GM. Matches RunFusionHighPrecision.
 */

#pragma once
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "fusion/default_fusion_op.h"
#include "../utils/common_utils.h"
#include "../utils/status_utils.h"
#include "../utils/device_utils.h"

namespace Cmct {
namespace Gemm {
namespace Block {

// Tag base so the kernel partial specialization can match any
// BlockEpilogueStreamKMixFusion<...> instantiation regardless of dtype/policy.
struct BlockEpilogueStreamKMixFusionBase {};

template <class OutType_, class MmOutType_, class DispatchPolicy_, int8_t INNER_PRECISE = 0>
class BlockEpilogueStreamKMixFusion : public BlockEpilogueStreamKMixFusionBase {
public:
    using BlockShape = Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = Coord<int64_t, int64_t, int64_t, int64_t>;

    struct Arguments {
        GM_ADDR cGmAddr{nullptr};
        GM_ADDR x3GmAddr{nullptr};
        bool x3BatchBroadcast{false};
        uint64_t x3M{0};
    };

    using Params = Arguments;

    __aicore__ inline BlockEpilogueStreamKMixFusion() {}
    __aicore__ inline ~BlockEpilogueStreamKMixFusion() {}

    using OutType = OutType_;
    using MmOutType = MmOutType_;
    using DispatchPolicy = DispatchPolicy_;
    // HighPrecision when cube outputs float but the GM result is half/bf16.
    constexpr static bool IS_HIGH_PRECISION =
        (INNER_PRECISE == 0) && !AscendC::IsSameType<OutType, float>::value &&
        !AscendC::IsSameType<MmOutType, OutType>::value;

    // ---- HighPrecision stage tiling (float cube result exceeds UB for a 256x256 tile,
    // so AIC fixpipes and AIV consumes stage-by-stage with cross-core handshakes).
    // Shared compile-time constants between AIC (block_mmad_mix_streamk) and AIV (here).
    constexpr static int64_t STAGE_ROWS = 32;            // rows per stage (256/32 = 8 stages/tile)
    constexpr static uint16_t STAGE_FLAG_MOD = 4;        // rotate among 4 flagIds per direction
    constexpr static uint16_t STAGE_AIC_AIV_FLAG_BASE = 0; // AIC->AIV: flagIds 0..3
    constexpr static uint16_t STAGE_AIV_AIC_FLAG_BASE = 4; // AIV->AIC: flagIds 4..7
    constexpr static uint16_t AIC_SYNC_AIV_MODE = 4;

    AscendC::GlobalTensor<OutType> cGlobal_;
    AscendC::GlobalTensor<OutType> x3Global_;

    // basic args
    uint64_t m_ = 0;
    uint64_t n_ = 0;
    bool x3BatchBroadcast_ = false;
    uint64_t x3M_ = 0;

    constexpr static uint16_t ZERO_FLAG = 0;

    // shared UB: AIC fixpipes MmOutType here, AIV reads from here.
    AscendC::LocalTensor<MmOutType> ubLocal_{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
    AscendC::LocalTensor<MmOutType> ubLocalTmp_;
    int64_t ubBaseOffset_{0};

    __aicore__ inline void Init(Params const& params, BlockShape problemShape)
    {
        m_ = Get<MNK_M>(problemShape);
        n_ = Get<MNK_N>(problemShape);
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ OutType*>(params.cGmAddr));
        x3Global_.SetGlobalBuffer(reinterpret_cast<__gm__ OutType*>(params.x3GmAddr));
        x3BatchBroadcast_ = params.x3BatchBroadcast;
        x3M_ = params.x3M;
    }

    // AIC calls this to obtain the shared UB ping-pong slot it fixpipes into.
    __aicore__ inline auto GetTensor(uint64_t uBPingPong)
    {
        int64_t ubOffset = (uBPingPong * AscendC::TOTAL_UB_SIZE / sizeof(MmOutType)) >> 1;
        ubBaseOffset_ = ubOffset;
        ubLocalTmp_ = ubLocal_[ubOffset];
        return ubLocalTmp_;
    }

    // AIV consumes one DP tile from UB: read x3, Add/Mul, write to GM.
    // blockShape = {blkM, blkN, k, 0}; offsetC = element offset into cGM/x3GM.
    __aicore__ inline void Run(BlockShape const& blockShape, int64_t offsetC)
    {
        int64_t blockShapeM = Get<MNK_M>(blockShape);
        int64_t blockShapeN = Get<MNK_N>(blockShape);
        int64_t blockShapeNAlign = static_cast<int64_t>(Cmct::Gemm::Align(
            static_cast<uint64_t>(blockShapeN), static_cast<uint64_t>(AscendC::AuxGetC0Size<OutType>())));
        int64_t resultCount = blockShapeM * blockShapeNAlign;
        if (resultCount <= 0) {
            return;
        }

        int64_t ubHalfBytes = AscendC::TOTAL_UB_SIZE / 2;
        // cube result already occupies [ubBaseOffset_, +resultCount) MmOutType elems in UB.
        int64_t cubeBytes = (ubBaseOffset_ + resultCount) * static_cast<int64_t>(sizeof(MmOutType));
        int64_t availBytes = ubHalfBytes - cubeBytes;
        // Per row we additionally need (beyond the already-staged cube result):
        //   x3 (OutType) [+ x3-cast float (HighPrecision)]
        int64_t bytesPerRow = blockShapeNAlign * static_cast<int64_t>(sizeof(OutType));
        if constexpr (IS_HIGH_PRECISION) {
            bytesPerRow += blockShapeNAlign * static_cast<int64_t>(sizeof(float)); // x3 cast to float
        } else {
            static_assert(AscendC::IsSameType<MmOutType, OutType>::value,
                          "NormalPrecision requires MmOutType == OutType");
        }
        int64_t stageRows = (bytesPerRow > 0) ? (availBytes / bytesPerRow) : 0;
        if (stageRows <= 0) {
            return;
        }
        stageRows = AscendC::Std::min(stageRows, blockShapeM);

        if constexpr (IS_HIGH_PRECISION) {
            ProcessFusionHighPrecision(blockShapeM, blockShapeN, blockShapeNAlign, offsetC, resultCount, stageRows);
        } else {
            ProcessFusionNormal(blockShapeM, blockShapeN, blockShapeNAlign, offsetC, resultCount, stageRows);
        }
    }

    // NormalPrecision: cube result and x3 are both OutType (half/bf16). Add/Mul in half domain.
    __aicore__ inline void ProcessFusionNormal(int64_t blockShapeM, int64_t blockShapeN, int64_t blockShapeNAlign,
                                               int64_t offsetC, int64_t /*resultCount*/, int64_t stageRows)
    {
        AscendC::LocalTensor<OutType> mmLocal = ubLocalTmp_.template ReinterpretCast<OutType>();
        AscendC::DataCopyPadExtParams<OutType> padParams{false, 0, 0, 0};
        uint32_t x3DstStride = static_cast<uint32_t>((blockShapeNAlign - blockShapeN) * sizeof(OutType) /
                                                     UB_ALIGN_SIZE);
        uint32_t outSrcStride = static_cast<uint32_t>((blockShapeNAlign - blockShapeN) * sizeof(OutType) /
                                                      UB_ALIGN_SIZE);

        for (int64_t rowOffset = 0; rowOffset < blockShapeM; rowOffset += stageRows) {
            int64_t curRows = AscendC::Std::min(stageRows, blockShapeM - rowOffset);
            int64_t curCount = curRows * blockShapeNAlign;
            int64_t curOffset = offsetC + rowOffset * static_cast<int64_t>(n_);
            AscendC::LocalTensor<OutType> mmStageLocal = mmLocal[rowOffset * blockShapeNAlign];
            AscendC::LocalTensor<OutType> x3Local = mmStageLocal[curCount];

            // x3 GM offset honors batch broadcast (2D x3 broadcast over 3D output).
            int64_t x3Offset = curOffset;
            if (x3BatchBroadcast_ && x3M_ > 0) {
                x3Offset = x3Offset % static_cast<int64_t>(x3M_ * n_);
            }
            AscendC::DataCopyExtParams x3CopyParams{
                static_cast<uint16_t>(curRows), static_cast<uint32_t>(blockShapeN * sizeof(OutType)),
                static_cast<uint32_t>((n_ - blockShapeN) * sizeof(OutType)), x3DstStride, 0};
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
            AscendC::DataCopyPad(x3Local, x3Global_[x3Offset], x3CopyParams, padParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);

            if constexpr (DispatchPolicy::enableAdd) {
                AscendC::Add(mmStageLocal, mmStageLocal, x3Local, curCount);
            } else if constexpr (DispatchPolicy::enableMul) {
                AscendC::Mul(mmStageLocal, mmStageLocal, x3Local, curCount);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ZERO_FLAG);

            AscendC::DataCopyExtParams outCopyParams{
                static_cast<uint16_t>(curRows), static_cast<uint32_t>(blockShapeN * sizeof(OutType)), outSrcStride,
                static_cast<uint32_t>((n_ - blockShapeN) * sizeof(OutType)), 0};
            AscendC::DataCopyPad<OutType>(cGlobal_[curOffset], mmStageLocal, outCopyParams);
        }
    }

    // HighPrecision: cube fixpipes float into UB; x3(half) is cast to float, fused in float,
    // then cast back to half (RINT) and written to GM. Mirrors RunFusionHighPrecision
    // (block_epilogue_streamk_fusion.h L179-205), but the cube float is already in UB (no GM copy).
    __aicore__ inline void ProcessFusionHighPrecision(int64_t blockShapeM, int64_t blockShapeN,
                                                      int64_t blockShapeNAlign, int64_t offsetC,
                                                      int64_t /*resultCount*/, int64_t stageRows)
    {
        // mmFloatLocal: cube float result (written by AIC fixpipe), MmOutType == float here.
        AscendC::LocalTensor<float>& mmFloatLocal = ubLocalTmp_;
        AscendC::DataCopyPadExtParams<OutType> padParams{false, 0, 0, 0};
        uint32_t x3DstStride = static_cast<uint32_t>((blockShapeNAlign - blockShapeN) * sizeof(OutType) /
                                                     UB_ALIGN_SIZE);
        uint32_t outSrcStride = static_cast<uint32_t>((blockShapeNAlign - blockShapeN) * sizeof(OutType) /
                                                      UB_ALIGN_SIZE);

        for (int64_t rowOffset = 0; rowOffset < blockShapeM; rowOffset += stageRows) {
            int64_t curRows = AscendC::Std::min(stageRows, blockShapeM - rowOffset);
            int64_t curCount = curRows * blockShapeNAlign;
            int64_t curOffset = offsetC + rowOffset * static_cast<int64_t>(n_);
            // Stage UB layout (bytes), non-overlapping:
            //   [0, curCount*4)            : cube float result (mmStage)
            //   [curCount*4, +curCount*2)  : x3 half (OutType)
            //   [curCount*6, +curCount*4)  : x3 cast to float (Add/Mul operand)
            AscendC::LocalTensor<float> mmStage = mmFloatLocal[rowOffset * blockShapeNAlign];
            AscendC::LocalTensor<OutType> x3Half =
                mmStage[curCount].template ReinterpretCast<OutType>(); // starts at byte curCount*4
            // x3Half occupies curCount OutType elems = curCount*2 bytes = curCount/2 float slots.
            // Place x3Float after x3Half (non-overlapping), at float index curCount + ceil(curCount/2).
            AscendC::LocalTensor<float> x3Float =
                mmFloatLocal[rowOffset * blockShapeNAlign + curCount + (curCount + 1) / 2]
                    .template ReinterpretCast<float>();

            int64_t x3Offset = curOffset;
            if (x3BatchBroadcast_ && x3M_ > 0) {
                x3Offset = x3Offset % static_cast<int64_t>(x3M_ * n_);
            }
            AscendC::DataCopyExtParams x3CopyParams{
                static_cast<uint16_t>(curRows), static_cast<uint32_t>(blockShapeN * sizeof(OutType)),
                static_cast<uint32_t>((n_ - blockShapeN) * sizeof(OutType)), x3DstStride, 0};
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
            AscendC::DataCopyPad(x3Half, x3Global_[x3Offset], x3CopyParams, padParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);

            AscendC::Cast(x3Float, x3Half, AscendC::RoundMode::CAST_NONE, curCount);
            AscendC::PipeBarrier<PIPE_V>();

            if constexpr (DispatchPolicy::enableAdd) {
                AscendC::Add(mmStage, mmStage, x3Float, curCount);
            } else if constexpr (DispatchPolicy::enableMul) {
                AscendC::Mul(mmStage, mmStage, x3Float, curCount);
            }
            AscendC::PipeBarrier<PIPE_V>();

            // Cast float result back to half in place (reuse mmStage bytes as OutType).
            AscendC::LocalTensor<OutType> mmResult = mmStage.template ReinterpretCast<OutType>();
            AscendC::Cast(mmResult, mmStage, AscendC::RoundMode::CAST_RINT, curCount);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ZERO_FLAG);

            AscendC::DataCopyExtParams outCopyParams{
                static_cast<uint16_t>(curRows), static_cast<uint32_t>(blockShapeN * sizeof(OutType)), outSrcStride,
                static_cast<uint32_t>((n_ - blockShapeN) * sizeof(OutType)), 0};
            AscendC::DataCopyPad<OutType>(cGlobal_[curOffset], mmResult, outCopyParams);
        }
    }

    __aicore__ inline void operator()(BlockShape const& blockShape, int64_t offsetC) { Run(blockShape, offsetC); }

private:
    constexpr static uint64_t UB_ALIGN_SIZE = 32UL;
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
