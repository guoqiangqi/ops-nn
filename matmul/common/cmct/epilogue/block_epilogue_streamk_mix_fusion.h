/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root directory of the software repository for the full text of the License.
 */

/*!
 * \file block_epilogue_streamk_mix_fusion.h
 * \brief BlockEpilogue for the two-phase StreamK Mix path (ADD/MUL + x3).
 *
 *        Phase 1 (AIC): every mn tile fixpipes its L0C fp32 result (NoQuant) into a workspace
 *        GM slot keyed by the tile coord. DP tiles occupy 1 slot (kCnt=1), SK tiles occupy
 *        skKTileNum slots (one per K-slice).
 *
 *        Phase 2 (AIV, this epilogue): enumerate mn tiles. For each mn tile read its kCnt
 *        workspace slices, K-accumulate them (SK has skKTileNum slices), fuse with x3
 *        (Add/Mul) once, and write the result to GM. Reading + fusion is staged by rows so a
 *        256x256 float tile fits in UB (248KB).
 *
 *        Precision modes (mirrors block_epilogue_streamk_fusion.h RunFusion dispatch):
 *        - INNER_PRECISE == 1 (NormalPrecision): workspace is fp32; cast to OutType (half/bf16)
 *          after fusion-in-float. (Cube always writes fp32 NoQuant into workspace now.)
 *        - INNER_PRECISE == 0 (HighPrecision): same as above; the float-domain fusion is the
 *          high-precision path. MmOutType is float.
 *
 *        Note: the cube always emits fp32 into workspace regardless of MmOutType (CopyOut uses
 *        NoQuant), so this epilogue always accumulates in float and casts to OutType at the end.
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
        GM_ADDR workspaceGmAddr{nullptr}; // two-phase workspace (AIC fp32 slots)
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
    AscendC::GlobalTensor<float> workspaceGlobal_; // fp32 slots written by AIC

    // problem/tile geometry (set in Init)
    uint64_t m_ = 0;
    uint64_t n_ = 0;
    uint64_t mTileNum_ = 0;
    uint64_t nTileNum_ = 0;
    uint64_t skKTileNum_ = 1;
    uint64_t batch_ = 1;
    bool x3BatchBroadcast_ = false;
    uint64_t x3M_ = 0;

    constexpr static uint16_t ZERO_FLAG = 0;
    constexpr static uint64_t DATABLOCK_SIZE = 32UL; // bytes per DataCopy block unit (UB alignment)
    // A workspace slot is a 256x256 float block (65536 elems). Tiles smaller than 256 still
    // occupy a full slot (stride is fixed), so slots never overlap.
    constexpr static uint64_t SLOT_ELEMS = 256UL * 256UL;

    __aicore__ inline void Init(Params const& params, BlockShape problemShape, uint64_t mTileNum, uint64_t nTileNum,
                                uint64_t skKTileNum, uint64_t batch)
    {
        m_ = Get<MNK_M>(problemShape);
        n_ = Get<MNK_N>(problemShape);
        mTileNum_ = mTileNum;
        nTileNum_ = nTileNum;
        skKTileNum_ = skKTileNum > 0 ? skKTileNum : 1;
        batch_ = batch > 0 ? batch : 1;
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ OutType*>(params.cGmAddr));
        x3Global_.SetGlobalBuffer(reinterpret_cast<__gm__ OutType*>(params.x3GmAddr));
        workspaceGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.workspaceGmAddr));
        x3BatchBroadcast_ = params.x3BatchBroadcast;
        x3M_ = params.x3M;
    }

    // Compute the workspace slot (float element offset) for mn tile (mTile,nTile,bTile), K-slice k.
    __aicore__ inline uint64_t SlotOffset(int64_t mTile, int64_t nTile, int64_t bTile, int64_t kSlice)
    {
        uint64_t slot = (static_cast<uint64_t>(bTile) * nTileNum_ + static_cast<uint64_t>(nTile)) * mTileNum_ +
                        static_cast<uint64_t>(mTile);
        slot = slot * skKTileNum_ + static_cast<uint64_t>(kSlice);
        return slot * SLOT_ELEMS;
    }

    // Process one mn tile: read kCnt workspace slices, K-accumulate, fuse with x3, write GM.
    // coord = {mTile, nTile, 0, bTile}; blockShape = {blkM, blkN, 0, 0}.
    // cOffset = element offset into cGM/x3GM for this tile's top-left (b, mTile*blkM, nTile*blkN).
    __aicore__ inline void RunTile(BlockCoord const& coord, BlockShape const& blockShape, int64_t kCnt,
                                   int64_t cOffset)
    {
        int64_t mTile = Get<MNK_M>(coord);
        int64_t nTile = Get<MNK_N>(coord);
        int64_t bTile = Get<3>(coord);
        int64_t blkM = Get<MNK_M>(blockShape);
        int64_t blkN = Get<MNK_N>(blockShape);
#ifdef MIX_AIV_MIRROR_DIAG
        // DIAG: read workspace slot0 (now bf16) -> cast float -> mirror to cGM byte0 for host read.
        if (mTile == 0 && nTile == 0 && bTile == 0) {
            constexpr uint64_t MIRR_M = 32;
            constexpr uint64_t MIRR_N = 256;
            AscendC::LocalTensor<float> mirrUb{AscendC::TPosition::VECIN, 0,
                                               AscendC::TOTAL_UB_SIZE / sizeof(float)};
            uint32_t mirrRowBytes = static_cast<uint32_t>(MIRR_N * sizeof(float));
            AscendC::DataCopyExtParams mirrIn{static_cast<uint16_t>(MIRR_M), mirrRowBytes, 0, 0, 0};
            AscendC::DataCopyPadExtParams<float> mirrPad{false, 0, 0, 0};
            uint64_t slotOff = SlotOffset(0, 0, 0, 0);
            AscendC::DataCopyPad<float>(mirrUb, workspaceGlobal_[slotOff], mirrIn, mirrPad);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(0);
            AscendC::GlobalTensor<float> cGmFloat = cGlobal_.template ReinterpretCast<float>();
            AscendC::DataCopy(cGmFloat, mirrUb, static_cast<uint32_t>(MIRR_M * MIRR_N));
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(0);
            return;
        }
#endif
        if (blkM <= 0 || blkN <= 0 || kCnt <= 0) {
            return;
        }
        // paddedN: UB-side per-row float count, CeilAlign(blkN, BLOCK_SIZE=8 floats).
        uint64_t paddedN = static_cast<uint64_t>(Cmct::Gemm::CeilAlign(static_cast<uint64_t>(blkN), static_cast<uint64_t>(AscendC::ONE_BLK_SIZE)));
        // curAlignedN: GM-side per-row float stride written by AIC (Align(blkN, ONE_BLK_SIZE)).
        uint64_t curAlignedN = static_cast<uint64_t>(Cmct::Gemm::Align(static_cast<uint64_t>(blkN), static_cast<uint64_t>(AscendC::ONE_BLK_SIZE)));

        // UB capacity planning (arch35 AIV UB = 248KB = 253952 B). Live buffers per stage row
        // at peak (fusion phase): acc(float) + x3Float(float, reuses slice slot) + x3Half(OutType).
        // During K-accumulation: acc(float) + slice(float). Worst case = 2 float rows + x3Half.
        // Budget 4 float-rows-per-line to stay safely under UB (proven conservative; the prior
        // version crashed with su error info 0x18000000 = UB out-of-bounds).
        constexpr uint64_t UB_ROWS_GUARD = 4UL; // float-equivalent rows reserved per stage row
        uint64_t bytesPerRow = UB_ROWS_GUARD * static_cast<uint64_t>(paddedN) * sizeof(float);
        uint64_t ubBytes = static_cast<uint64_t>(AscendC::TOTAL_UB_SIZE);
        uint64_t stageRows = (bytesPerRow > 0) ? (ubBytes / bytesPerRow) : 0;
        if (stageRows == 0) {
            return;
        }
        stageRows = AscendC::Std::min(stageRows, static_cast<uint64_t>(blkM));

        AscendC::LocalTensor<float> ubTensor{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE / sizeof(float)};
        AscendC::DataCopyPadExtParams<float> wsPadParams{false, 0, 0, 0};

        for (uint64_t rowBase = 0; rowBase < static_cast<uint64_t>(blkM); rowBase += stageRows) {
            uint64_t curRows = AscendC::Std::min(stageRows, static_cast<uint64_t>(blkM) - rowBase);
            uint64_t tilePaddedSize = curRows * paddedN; // floats per slice in UB

            // acc slot [0, tilePaddedSize), scratch slice slot [tilePaddedSize, 2*tilePaddedSize).
            AscendC::LocalTensor<float> accLocal = ubTensor;
            AscendC::LocalTensor<float> sliceLocal = ubTensor[tilePaddedSize];

            // K-accumulate kCnt workspace slices into accLocal. workspace is fp32 NoQuant float
            // (matching original SK kernel). Row stride = curAlignedN floats.
            uint32_t wsRowBytes = static_cast<uint32_t>(blkN * sizeof(float));
            uint32_t wsSrcGap = static_cast<uint32_t>((curAlignedN - blkN) * sizeof(float));
            uint32_t wsDstGap = static_cast<uint32_t>(
                (paddedN * sizeof(float) - Cmct::Gemm::CeilAlign(static_cast<uint64_t>(blkN) * sizeof(float), DATABLOCK_SIZE)) /
                DATABLOCK_SIZE);
            AscendC::DataCopyPadExtParams<float> wsPadParams{false, 0, 0, 0};
            for (uint64_t k = 0; k < static_cast<uint64_t>(kCnt); ++k) {
                uint64_t slotOff = SlotOffset(mTile, nTile, bTile, static_cast<int64_t>(k));
                uint64_t gmOff = slotOff + rowBase * curAlignedN;
                AscendC::DataCopyExtParams wsParams{static_cast<uint16_t>(curRows), wsRowBytes, wsSrcGap, wsDstGap, 0};
                if (k == 0) {
                    AscendC::DataCopyPad<float>(accLocal, workspaceGlobal_[gmOff], wsParams, wsPadParams);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
                } else {
                    AscendC::DataCopyPad<float>(sliceLocal, workspaceGlobal_[gmOff], wsParams, wsPadParams);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
                    AscendC::Add(accLocal, accLocal, sliceLocal, static_cast<uint32_t>(tilePaddedSize));
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }
            // DP tile with kCnt == 1 still needs the MTE2_V handshake above; if kCnt == 0 path is
            // impossible (guarded), accLocal now holds the K-accumulated float result for this stage.

#ifdef MIX_WS_DIAG
            // DIAG: skip x3 fusion entirely; cast the raw workspace accumulation straight to GM.
            // If cGM ~= golden mm -> workspace data is correct, NaN comes from the fusion path.
            // If cGM is still NaN/garbage -> workspace itself is wrong (AIC write or AIV read slot/stride).
            {
                AscendC::LocalTensor<OutType> diagResult = accLocal.template ReinterpretCast<OutType>();
                AscendC::Cast(diagResult, accLocal, AscendC::RoundMode::CAST_RINT, static_cast<uint32_t>(tilePaddedSize));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ZERO_FLAG);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ZERO_FLAG);
                uint32_t diagSrcGap = static_cast<uint32_t>(
                    (paddedN * sizeof(OutType) - Cmct::Gemm::CeilAlign(static_cast<uint64_t>(blkN) * sizeof(OutType), DATABLOCK_SIZE)) /
                    DATABLOCK_SIZE);
                int64_t diagOffset = cOffset + static_cast<int64_t>(rowBase) * static_cast<int64_t>(n_);
                AscendC::DataCopyExtParams diagParams{static_cast<uint16_t>(curRows),
                    static_cast<uint32_t>(blkN * sizeof(OutType)), static_cast<uint32_t>((n_ - blkN) * sizeof(OutType)),
                    diagSrcGap, 0};
                AscendC::DataCopyPad<OutType>(cGlobal_[diagOffset], diagResult, diagParams);
            }
#else
            // Fusion: load x3, cast to float, Add/Mul, cast back to OutType, write GM.
            AscendC::LocalTensor<OutType> x3Half = ubTensor[2UL * tilePaddedSize].template ReinterpretCast<OutType>();
            AscendC::LocalTensor<float> x3Float = ubTensor[tilePaddedSize]; // reuse slice slot after K-accum done
            int64_t curOffset = cOffset + static_cast<int64_t>(rowBase) * static_cast<int64_t>(n_);
            int64_t x3Offset = curOffset;
            if (x3BatchBroadcast_ && x3M_ > 0) {
                x3Offset = x3Offset % static_cast<int64_t>(x3M_ * n_);
            }
            AscendC::DataCopyPadExtParams<OutType> x3PadParams{false, 0, 0, 0};
            // x3DstGap must use sizeof(OutType) (matches AIC write stride and the original SK
            // epilogue LoadX3Padded L250-252). Using sizeof(float) here made the UB row stride
            // 2x too large -> Cast read mis-aligned x3 -> fusion produced mm-only / NaN output.
            uint32_t x3DstGap = static_cast<uint32_t>(
                (paddedN * sizeof(OutType) - Cmct::Gemm::CeilAlign(static_cast<uint64_t>(blkN) * sizeof(OutType), DATABLOCK_SIZE)) /
                DATABLOCK_SIZE);
            AscendC::DataCopyExtParams x3Params{static_cast<uint16_t>(curRows),
                static_cast<uint32_t>(blkN * sizeof(OutType)), static_cast<uint32_t>((n_ - blkN) * sizeof(OutType)),
                x3DstGap, 0};
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
            AscendC::DataCopyPad(x3Half, x3Global_[x3Offset], x3Params, x3PadParams);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);

            AscendC::Cast(x3Float, x3Half, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(tilePaddedSize));
            AscendC::PipeBarrier<PIPE_V>();
            if constexpr (DispatchPolicy::enableAdd) {
                AscendC::Add(accLocal, accLocal, x3Float, static_cast<uint32_t>(tilePaddedSize));
            } else if constexpr (DispatchPolicy::enableMul) {
                AscendC::Mul(accLocal, accLocal, x3Float, static_cast<uint32_t>(tilePaddedSize));
            }
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::LocalTensor<OutType> resultLocal = accLocal.template ReinterpretCast<OutType>();
            AscendC::Cast(resultLocal, accLocal, AscendC::RoundMode::CAST_RINT, static_cast<uint32_t>(tilePaddedSize));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ZERO_FLAG);

            uint32_t outSrcGap = static_cast<uint32_t>(
                (paddedN * sizeof(OutType) - Cmct::Gemm::CeilAlign(static_cast<uint64_t>(blkN) * sizeof(OutType), DATABLOCK_SIZE)) /
                DATABLOCK_SIZE);
            AscendC::DataCopyExtParams outParams{static_cast<uint16_t>(curRows),
                static_cast<uint32_t>(blkN * sizeof(OutType)), outSrcGap,
                static_cast<uint32_t>((n_ - blkN) * sizeof(OutType)), 0};
            AscendC::DataCopyPad<OutType>(cGlobal_[curOffset], resultLocal, outParams);
#endif
        }
    }

private:
    constexpr static uint64_t UB_ALIGN_SIZE = 32UL;
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
