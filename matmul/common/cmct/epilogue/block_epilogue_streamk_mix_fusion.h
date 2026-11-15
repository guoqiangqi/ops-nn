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
 * \brief AIV epilogue for the shared-UB StreamK Mix path (ADD/MUL + x3).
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
        GM_ADDR workspaceGmAddr{nullptr};
        bool x3BatchBroadcast{false};
        uint64_t x3M{0};
    };

    // Params mirrors Arguments (Init takes it plus problem/tile geometry).
    struct Params {
        GM_ADDR cGmAddr{nullptr};
        GM_ADDR x3GmAddr{nullptr};
        GM_ADDR workspaceGmAddr{nullptr};
        bool x3BatchBroadcast{false};
        uint64_t x3M{0};
    };

    __aicore__ inline BlockEpilogueStreamKMixFusion() {}
    __aicore__ inline ~BlockEpilogueStreamKMixFusion() {}

    using OutType = OutType_;
    using MmOutType = MmOutType_;
    using DispatchPolicy = DispatchPolicy_;

    AscendC::GlobalTensor<OutType> cGlobal_;
    AscendC::GlobalTensor<OutType> x3Global_;
    // The Fixpipe split-M route writes each AIV's rows to its local VECIN slice. One slot (depth 1):
    // AIC and AIV strictly alternate per tile (see the kernel's per-tile handshake).
    AscendC::LocalTensor<MmOutType> ubTile_{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE / sizeof(MmOutType)};

    // problem/tile geometry (set in Init)
    uint64_t m_ = 0;
    uint64_t n_ = 0;
    uint64_t batch_ = 1;
    bool x3BatchBroadcast_ = false;
    uint64_t x3M_ = 0;

    constexpr static uint16_t ZERO_FLAG = 0;
    constexpr static uint64_t DATABLOCK_SIZE = 32UL; // bytes per DataCopy block unit (UB alignment)
    constexpr static uint64_t TASK_RATION = 2UL;     // producer splits M across two AIVs

    __aicore__ inline static bool CanRunTile(BlockShape const& blockShape)
    {
        int64_t blkM = Get<MNK_M>(blockShape);
        int64_t blkN = Get<MNK_N>(blockShape);
        if (blkM <= 0 || blkN <= 0) {
            return true;
        }
        uint64_t mmC0 = static_cast<uint64_t>(AscendC::AuxGetC0Size<MmOutType>());
        uint64_t outDmaAlign = DATABLOCK_SIZE / sizeof(OutType);
        uint64_t rowAlign = mmC0 > outDmaAlign ? mmC0 : outDmaAlign;
        uint64_t paddedN = Cmct::Gemm::Align(static_cast<uint64_t>(blkN), rowAlign);
        constexpr bool floatMm = AscendC::IsSameType<MmOutType, float>::value;
        constexpr uint64_t scratchBytesPerElem = (floatMm ? 1UL : 2UL) * sizeof(float) + sizeof(OutType);
        // Divide first so malformed large dimensions cannot wrap a footprint product.
        uint64_t bytesPerPaddedColumn = static_cast<uint64_t>(AscendC::TOTAL_UB_SIZE) / paddedN;
        uint64_t maxRows = (static_cast<uint64_t>(blkM) + TASK_RATION - 1) / TASK_RATION;
        return bytesPerPaddedColumn >= scratchBytesPerElem &&
               maxRows <= (bytesPerPaddedColumn - scratchBytesPerElem) / sizeof(MmOutType);
    }

    // Returns the shared UB tile the AIC fixpipes into. countId is accepted for API symmetry but
    // only slot 0 is used (depth-1 handshake).
    __aicore__ inline AscendC::LocalTensor<MmOutType> GetTensor(int64_t countId)
    {
        (void)countId;
        return ubTile_;
    }

    __aicore__ inline void Init(Params const& params, BlockShape problemShape, uint64_t mTileNum, uint64_t nTileNum,
                                uint64_t skKTileNum, uint64_t batch)
    {
        m_ = Get<MNK_M>(problemShape);
        n_ = Get<MNK_N>(problemShape);
        (void)mTileNum;
        (void)nTileNum;
        (void)skKTileNum;
        batch_ = batch > 0 ? batch : 1;
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ OutType*>(params.cGmAddr));
        x3Global_.SetGlobalBuffer(reinterpret_cast<__gm__ OutType*>(params.x3GmAddr));
        x3BatchBroadcast_ = params.x3BatchBroadcast;
        x3M_ = params.x3M;
    }

    // Process one mn tile: the AIC already fixpiped the K-accumulated mm result (MmOutType) into
    // the shared UB tile ubTile_ (row stride = Align(blkN, C0)). AIV reads it in-place by stages,
    // casts to float, fuses x3 (Add/Mul, loaded from GM), casts back to OutType, and writes cGM.
    // coord = {mTile, nTile, 0, bTile}; blockShape = {blkM, blkN, 0, 0}.
    // cOffset = full-matrix row-major offset (b, mTile*baseM, nTile*baseN) into cGM/x3GM.
    // Success includes an empty AIV slice. Only success may release the paired AIC;
    // on invalid UB layout, trap and report failure without acknowledging the tile.
    __aicore__ inline bool RunTile(BlockCoord const& coord, BlockShape const& blockShape, int64_t kCnt, int64_t cOffset)
    {
        (void)coord;
        int64_t blkM = Get<MNK_M>(blockShape);
        int64_t blkN = Get<MNK_N>(blockShape);
        (void)kCnt; // K already accumulated in L0C on the AIC side; AIV reads UB once.
        if (blkM <= 0 || blkN <= 0) {
            return true;
        }
        if (!CanRunTile(blockShape)) {
            AscendC::Trap();
            return false;
        }
        // M-row split across AIV sub-blocks (mirrors BlockEpilogueElementwise::Run L103-108). Both
        // VEC0 and VEC1 run RunTile; each fuses only its own contiguous half of the M rows so the
        // two never write the same GM rows. taskRation (=2) sub-blocks split blkM into halves.
        constexpr int64_t taskRation = static_cast<int64_t>(TASK_RATION);
        int64_t subIdx = static_cast<int64_t>(AscendC::GetSubBlockIdx());
        int64_t halfM = (blkM + taskRation - 1) / taskRation;
        int64_t rowStart = subIdx * halfM;
        int64_t rowEnd = AscendC::Std::min((subIdx + 1) * halfM, blkM);
        int64_t myRowsTotal = rowEnd - rowStart;
        if (myRowsTotal <= 0) {
            return true;
        }
        // Match the producer stride. FP32 fixpipe output is padded to the output DMA's
        // 32-byte alignment so the MM source and x3/result stages share one row layout.
        uint64_t mmC0 = static_cast<uint64_t>(AscendC::AuxGetC0Size<MmOutType>());
        uint64_t outDmaAlign = DATABLOCK_SIZE / sizeof(OutType);
        uint64_t rowAlign = mmC0 > outDmaAlign ? mmC0 : outDmaAlign;
        uint64_t mmStride = static_cast<uint64_t>(Cmct::Gemm::Align(static_cast<uint64_t>(blkN), rowAlign));
        uint64_t paddedN = mmStride;
        uint64_t mmRegionElems = static_cast<uint64_t>(myRowsTotal) * mmStride;

        AscendC::LocalTensor<MmOutType> mmTile = ubTile_; // local split-M result, row stride mmStride
        // The incoming MM tile and AIV scratch share this UB. Reserve the MM rows before
        // placing scratch so vector stages cannot overwrite unread source rows.
        // FP32 MM rows are fused in-place; only lower-precision MM needs a promoted copy.
        constexpr bool floatMm = AscendC::IsSameType<MmOutType, float>::value;
        constexpr uint64_t scratchBytesPerElem = (floatMm ? 1UL : 2UL) * sizeof(float) + sizeof(OutType);
        uint64_t scratchBytesPerRow = paddedN * scratchBytesPerElem;
        uint64_t ubBytes = static_cast<uint64_t>(AscendC::TOTAL_UB_SIZE);
        uint64_t mmRegionBytes = mmRegionElems * sizeof(MmOutType);
        if (mmRegionBytes > ubBytes || scratchBytesPerRow > ubBytes - mmRegionBytes) {
            AscendC::Trap();
            return false;
        }
        uint64_t scratchBytes = ubBytes - mmRegionBytes;
        uint64_t stageRows = (scratchBytesPerRow > 0) ? (scratchBytes / scratchBytesPerRow) : 0;
        if (stageRows == 0) {
            AscendC::Trap();
            return false;
        }
        stageRows = AscendC::Std::min(stageRows, static_cast<uint64_t>(myRowsTotal));
        AscendC::LocalTensor<float> scratchF = ubTile_[mmRegionElems].template ReinterpretCast<float>();

        AscendC::DataCopyPadExtParams<OutType> x3PadParams{false, 0, 0, 0};

        for (uint64_t rowBase = static_cast<uint64_t>(rowStart); rowBase < static_cast<uint64_t>(rowEnd);
             rowBase += stageRows) {
            uint64_t curRows = AscendC::Std::min(stageRows, static_cast<uint64_t>(rowEnd) - rowBase);
            uint64_t localRowBase = rowBase - static_cast<uint64_t>(rowStart);
            uint64_t stageElems = curRows * paddedN; // float/OutType elems per stage in scratch

            AscendC::LocalTensor<float> accLocal = scratchF;
            AscendC::LocalTensor<float> x3Float = scratchF[floatMm ? 0 : stageElems];
            AscendC::LocalTensor<OutType> x3Half = scratchF[(floatMm ? 1UL : 2UL) * stageElems]
                                                       .template ReinterpretCast<OutType>();

            // High-precision Add receives FP32 MM rows directly; lower precision paths
            // promote their fixpipe output before fusion.
            AscendC::LocalTensor<MmOutType> mmRows = mmTile[localRowBase * mmStride];
            if constexpr (AscendC::IsSameType<MmOutType, float>::value) {
                accLocal = mmRows;
            } else {
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
                AscendC::Cast(accLocal, mmRows, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(stageElems));
                AscendC::PipeBarrier<PIPE_V>();
            }

            // Fusion: load x3 from GM, cast to float, Add/Mul.
            int64_t curOffset = cOffset + static_cast<int64_t>(rowBase) * static_cast<int64_t>(n_);
            int64_t x3Offset = curOffset;
            if (x3BatchBroadcast_ && x3M_ > 0) {
                x3Offset = x3Offset % static_cast<int64_t>(x3M_ * n_);
            }
            // Before MTE2 overwrites the scratch range, consume the preceding stage's MTE3
            // completion event. This is the standard MTE3->MTE2 reuse sequence.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
            uint32_t x3DstGap = static_cast<uint32_t>(
                (paddedN * sizeof(OutType) -
                 Cmct::Gemm::CeilAlign(static_cast<uint64_t>(blkN) * sizeof(OutType), DATABLOCK_SIZE)) /
                DATABLOCK_SIZE);
            AscendC::DataCopyExtParams x3Params{static_cast<uint16_t>(curRows),
                                                static_cast<uint32_t>(blkN * sizeof(OutType)),
                                                static_cast<uint32_t>((n_ - blkN) * sizeof(OutType)), x3DstGap, 0};
            AscendC::DataCopyPad(x3Half, x3Global_[x3Offset], x3Params, x3PadParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);

            AscendC::Cast(x3Float, x3Half, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(stageElems));
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (DispatchPolicy::enableAdd) {
                AscendC::Add(accLocal, accLocal, x3Float, static_cast<uint32_t>(stageElems));
            } else if constexpr (DispatchPolicy::enableMul) {
                AscendC::Mul(accLocal, accLocal, x3Float, static_cast<uint32_t>(stageElems));
            }
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<OutType> resultLocal = x3Half;
            AscendC::Cast(resultLocal, accLocal, AscendC::RoundMode::CAST_RINT, static_cast<uint32_t>(stageElems));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ZERO_FLAG);

            uint32_t outSrcGap = static_cast<uint32_t>(
                (paddedN * sizeof(OutType) -
                 Cmct::Gemm::CeilAlign(static_cast<uint64_t>(blkN) * sizeof(OutType), DATABLOCK_SIZE)) /
                DATABLOCK_SIZE);
            AscendC::DataCopyExtParams outParams{static_cast<uint16_t>(curRows),
                                                 static_cast<uint32_t>(blkN * sizeof(OutType)), outSrcGap,
                                                 static_cast<uint32_t>((n_ - blkN) * sizeof(OutType)), 0};
            AscendC::DataCopyPad<OutType>(cGlobal_[curOffset], resultLocal, outParams);
        }
        return true;
    }

private:
    constexpr static uint64_t UB_ALIGN_SIZE = 32UL;
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
