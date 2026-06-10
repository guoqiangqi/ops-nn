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
 * \file block_epilogue_streamk_fusion.h
 * \brief BlockEpilogue for StreamK path with FusionOp (Add/Mul).
 *        After accumulating K partial sums from workspace in UB, this epilogue
 *        reads x3 from GM, does Add/Mul in UB, then writes the fused result to GM.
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

template <class WorkspaceType_, class OutType_, class DispatchPolicy_>
class BlockEpilogueStreamKFusion {
public:
    using BlockShape = Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = Coord<int64_t, int64_t, int64_t, int64_t>;

    struct Arguments {
        GM_ADDR cGmAddr{nullptr};
        GM_ADDR workspaceGmAddr{nullptr};
        GM_ADDR x3GmAddr{nullptr};
    };

    using Params = Arguments;

    __aicore__ inline BlockEpilogueStreamKFusion() {}
    __aicore__ inline ~BlockEpilogueStreamKFusion() {}

    using WorkspaceType = WorkspaceType_;
    using OutType = OutType_;
    using DispatchPolicy = DispatchPolicy_;
    constexpr static MatMulL0C2Out L0C2OutModel = DispatchPolicy_::fixpOpti_;

    AscendC::GlobalTensor<OutType> cGlobal_;
    AscendC::GlobalTensor<WorkspaceType> workspaceGlobal_;
    AscendC::GlobalTensor<OutType> x3Global_;

    // basic args
    uint64_t m_ = 0;
    uint64_t n_ = 0;
    uint64_t mL1_ = 0;
    uint64_t nL1_ = 0;
    uint64_t bCnt_ = 0;
    uint64_t mCnt_ = 0;
    uint64_t nCnt_ = 0;
    uint64_t kCnt_ = 0;
    uint64_t round_ = 1;
    uint64_t aivMte2Num_ = 0;
    uint64_t usedCoreNum_ = 0;

    constexpr static uint16_t FLAG_0 = 0;

    struct AivParams {
        uint64_t indexParams = 0;
        uint64_t bCntIndex = 0;
        uint64_t mCntIndex = 0;
        uint64_t nCntIndex = 0;
        uint64_t kCntIndex = 0;
        uint64_t curML1InAiv = 0;
        uint64_t curNL1InAiv = 0;
        uint64_t curAlignedNInAiv = 0;
        uint64_t fusionAlignedN = 0;
    };
    AivParams aivParams_;

    uint64_t mBurstBase_ = 0;

    struct CopyGm2UbParams {
        uint64_t kCnt = 0;
        uint64_t offsetWorkspaceGM = 0;
        uint64_t mBurstOri = 0;
        uint64_t mBurst = 0;
        uint64_t burstLen = 0;
        uint64_t srcGap = 0;
    };
    CopyGm2UbParams copyGm2UbParams_;

    struct CopyUb2GmParams {
        uint64_t mLength = 0;
        uint64_t burstLen = 0;
        uint64_t offsetCGm = 0;
        uint64_t srcGap = 0;
        uint64_t dstGap = 0;
    };
    CopyUb2GmParams copyUb2GmParams_;

    __aicore__ inline void Init(Params const& params, BlockShape blockShapeInAiv, BlockShape tileL1ShapeInAiv,
                                BlockCoord coordInAiv, uint64_t usedCoreNum, bool checkIsSkScene)
    {
        m_ = Get<MNK_M>(blockShapeInAiv);
        n_ = Get<MNK_N>(blockShapeInAiv);
        mL1_ = Get<MNK_M>(tileL1ShapeInAiv);
        nL1_ = Get<MNK_N>(tileL1ShapeInAiv);
        bCnt_ = Get<MNK_B>(coordInAiv);
        mCnt_ = Get<MNK_M>(coordInAiv);
        nCnt_ = Get<MNK_N>(coordInAiv);
        kCnt_ = Get<MNK_K>(coordInAiv);
        usedCoreNum_ = usedCoreNum;
        aivMte2Num_ = checkIsSkScene ? AscendC::GetTaskRation() : AscendC::BLOCK_CUBE;
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ OutType*>(params.cGmAddr));
        workspaceGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ WorkspaceType*>(params.workspaceGmAddr));
        x3Global_.SetGlobalBuffer(reinterpret_cast<__gm__ OutType*>(params.x3GmAddr));
        ICachePreLoad(NUM_TWO);
        if (!checkIsSkScene) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(FLAG_0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(FLAG_0);
        }
    }

    __aicore__ inline void Run()
    {
        UpdateAivBasicIndex();
        UpdateAivBasicBlock();
        for (uint64_t index = 0; index < aivMte2Num_; index++) {
            UpdateAivParams(index);
            if (copyGm2UbParams_.mBurst == 0) { return; }

            if (aivParams_.curNL1InAiv == n_) {
                RunFlatPath();
            } else if constexpr (L0C2OutModel == MatMulL0C2Out::ND_FIXPIPE_1_2) {
                RunFixpipePath();
            } else {
                RunAlignedRowPath();
            }
        }
    }

    // === Path 1: Flat path (curNL1InAiv == n_, data contiguous in workspace) ===
    __aicore__ inline void RunFlatPath()
    {
        LocalTensor<float> ubAddTensor{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
        DataCopyExtParams dataCopyExtParams{static_cast<uint16_t>(copyGm2UbParams_.kCnt),
                                            static_cast<uint32_t>(copyGm2UbParams_.burstLen * sizeof(float)),
                                            static_cast<uint32_t>(copyGm2UbParams_.srcGap * sizeof(float)), 0, 0};
        DataCopyPad<float>(ubAddTensor, workspaceGlobal_[copyGm2UbParams_.offsetWorkspaceGM],
                           dataCopyExtParams, {false, 0, 0, 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(FLAG_0);

        for (uint64_t i = 1; i < copyGm2UbParams_.kCnt; ++i) {
            Add(ubAddTensor, ubAddTensor, ubAddTensor[i * copyGm2UbParams_.burstLen],
                copyGm2UbParams_.burstLen);
        }

        uint64_t flatElemCnt = copyGm2UbParams_.mBurst * aivParams_.curNL1InAiv;
        uint64_t flatAlignedCnt = CeilAlign(flatElemCnt, BLOCK_SIZE);
        uint64_t castBufOffset = copyGm2UbParams_.kCnt * copyGm2UbParams_.burstLen;

        if constexpr (sizeof(OutType) == sizeof(half)) {
            AscendC::LocalTensor<OutType> ubCastDst =
                ubAddTensor[castBufOffset].template ReinterpretCast<OutType>();
            Cast(ubCastDst, ubAddTensor, RoundMode::CAST_RINT, flatAlignedCnt);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::LocalTensor<OutType> ubX3 = ubCastDst[flatAlignedCnt];
            // x3 contiguous in GM (curNL1==n_), flat load
            uint32_t flatBytes = static_cast<uint32_t>(CeilAlign(flatElemCnt, BLOCK_SIZE) * sizeof(OutType));
            DataCopyExtParams x3Params{1, flatBytes, 0, 0, 0};
            AscendC::DataCopyPad(ubX3, x3Global_[copyUb2GmParams_.offsetCGm], x3Params, {false, 0, 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(FLAG_0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(FLAG_0);
            if constexpr (DispatchPolicy::enableAdd) {
                AscendC::Add(ubCastDst, ubCastDst, ubX3, flatAlignedCnt);
            } else if constexpr (DispatchPolicy::enableMul) {
                AscendC::Mul(ubCastDst, ubCastDst, ubX3, flatAlignedCnt);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(FLAG_0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(FLAG_0);
            DataCopyExtParams ub2gmParams{static_cast<uint16_t>(copyUb2GmParams_.mLength),
                static_cast<uint32_t>(copyUb2GmParams_.burstLen * sizeof(OutType)),
                0, static_cast<uint32_t>(copyUb2GmParams_.dstGap * sizeof(OutType)), 0};
            DataCopyPad<OutType, PaddingMode::Compact>(
                cGlobal_[copyUb2GmParams_.offsetCGm], ubCastDst, ub2gmParams);
        } else {
            AscendC::LocalTensor<OutType> ubX3 =
                ubAddTensor[castBufOffset].template ReinterpretCast<OutType>();
            uint32_t flatBytes = static_cast<uint32_t>(CeilAlign(flatElemCnt, BLOCK_SIZE) * sizeof(OutType));
            DataCopyExtParams x3Params{1, flatBytes, 0, 0, 0};
            AscendC::DataCopyPad(ubX3, x3Global_[copyUb2GmParams_.offsetCGm], x3Params, {false, 0, 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(FLAG_0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(FLAG_0);
            if constexpr (DispatchPolicy::enableAdd) {
                AscendC::Add(ubAddTensor, ubAddTensor, ubX3, flatAlignedCnt);
            } else if constexpr (DispatchPolicy::enableMul) {
                AscendC::Mul(ubAddTensor, ubAddTensor, ubX3, flatAlignedCnt);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(FLAG_0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(FLAG_0);
            DataCopyExtParams ub2gmParams{static_cast<uint16_t>(copyUb2GmParams_.mLength),
                static_cast<uint32_t>(copyUb2GmParams_.burstLen * sizeof(OutType)),
                0, static_cast<uint32_t>(copyUb2GmParams_.dstGap * sizeof(OutType)), 0};
            DataCopyPad<OutType, PaddingMode::Compact>(
                cGlobal_[copyUb2GmParams_.offsetCGm], ubAddTensor, ub2gmParams);
        }
    }

    // === Path 2: FIXPIPE path (curAlignedNInAiv already 32B aligned via CeilAlign to ONE_BLK_SIZE) ===
    __aicore__ inline void RunFixpipePath()
    {
        LocalTensor<float> ubAddTensor{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
        DataCopyExtParams dataCopyExtParams{static_cast<uint16_t>(copyGm2UbParams_.kCnt),
                                            static_cast<uint32_t>(copyGm2UbParams_.burstLen * sizeof(float)),
                                            static_cast<uint32_t>(copyGm2UbParams_.srcGap * sizeof(float)), 0, 0};
        DataCopyPad<float>(ubAddTensor, workspaceGlobal_[copyGm2UbParams_.offsetWorkspaceGM],
                           dataCopyExtParams, {false, 0, 0, 0});
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(FLAG_0);

        for (uint64_t i = 1; i < copyGm2UbParams_.kCnt; ++i) {
            Add(ubAddTensor, ubAddTensor, ubAddTensor[i * copyGm2UbParams_.burstLen],
                copyGm2UbParams_.burstLen);
        }
        uint64_t castBufOffset = copyGm2UbParams_.kCnt * copyGm2UbParams_.burstLen;

        if constexpr (sizeof(OutType) == sizeof(half)) {
            ProcessRowAligned(ubAddTensor, aivParams_.curAlignedNInAiv, castBufOffset);
        } else {
            ProcessRowAlignedFloat(ubAddTensor, aivParams_.curAlignedNInAiv, castBufOffset);
        }
    }

    // === Path 3: Aligned-row path (non-FIXPIPE, curNL1InAiv != n_) ===
    __aicore__ inline void RunAlignedRowPath()
    {
        LocalTensor<float> ubAddTensor{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
        uint64_t wsAlignedN = aivParams_.fusionAlignedN;
        uint64_t paddedBurstLen = CeilAlign(copyGm2UbParams_.mBurst * wsAlignedN, BLOCK_SIZE);

        // Load workspace row by row with 32B-aligned stride
        uint64_t wsBaseGM = copyGm2UbParams_.offsetWorkspaceGM;
        for (uint64_t k = 0; k < copyGm2UbParams_.kCnt; ++k) {
            uint64_t gmOffset = wsBaseGM + k * BLOCK_BASE_M * BLOCK_BASE_N;
            uint64_t ubOffset = k * paddedBurstLen;
            for (uint64_t row = 0; row < copyGm2UbParams_.mBurst; ++row) {
                uint64_t rowGm = gmOffset + row * aivParams_.curAlignedNInAiv;
                uint64_t rowUb = ubOffset + row * wsAlignedN;
                DataCopyExtParams rowParams{1,
                    static_cast<uint32_t>(aivParams_.curNL1InAiv * sizeof(float)), 0, 0, 0};
                DataCopyPad<float>(ubAddTensor[rowUb], workspaceGlobal_[rowGm],
                                   rowParams, {false, 0, 0, 0});
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(FLAG_0);

        // Accumulate K tiles
        for (uint64_t i = 1; i < copyGm2UbParams_.kCnt; ++i) {
            Add(ubAddTensor, ubAddTensor, ubAddTensor[i * paddedBurstLen], paddedBurstLen);
        }
        uint64_t castBufOffset = copyGm2UbParams_.kCnt * paddedBurstLen;

        if constexpr (sizeof(OutType) == sizeof(half)) {
            ProcessRowAligned(ubAddTensor, wsAlignedN, castBufOffset);
        } else {
            ProcessRowAlignedFloat(ubAddTensor, wsAlignedN, castBufOffset);
        }
    }

    // --- Row-aligned helpers (shared by FIXPIPE and Aligned-Row paths) ---
    __aicore__ inline void ProcessRowAligned(AscendC::LocalTensor<float>& ubAddTensor,
                                             uint64_t wsRowStride, uint64_t castBufOffset)
    {
        uint64_t outAlignedN = CeilAlign(aivParams_.curNL1InAiv * sizeof(OutType), UB_ALIGN_SIZE) / sizeof(OutType);
        AscendC::LocalTensor<OutType> ubCastDst =
            ubAddTensor[castBufOffset].template ReinterpretCast<OutType>();

        for (uint64_t row = 0; row < copyGm2UbParams_.mBurst; ++row) {
            uint64_t srcOff = row * wsRowStride;
            uint64_t dstOff = row * outAlignedN;
            Cast(ubCastDst[dstOff], ubAddTensor[srcOff], RoundMode::CAST_RINT, aivParams_.curNL1InAiv);
        }
        AscendC::PipeBarrier<PIPE_V>();

        uint64_t x3BufOffset = copyGm2UbParams_.mBurst * outAlignedN;
        AscendC::LocalTensor<OutType> ubX3 = ubCastDst[x3BufOffset];
        LoadX3Rows(ubX3, outAlignedN);
        FuseRows(ubCastDst, ubX3, outAlignedN, outAlignedN);
        CopyRowResultToGm(ubCastDst, outAlignedN);
    }

    __aicore__ inline void ProcessRowAlignedFloat(AscendC::LocalTensor<float>& ubAddTensor,
                                                   uint64_t wsRowStride, uint64_t castBufOffset)
    {
        uint64_t outAlignedN = CeilAlign(aivParams_.curNL1InAiv * sizeof(OutType), UB_ALIGN_SIZE) / sizeof(OutType);
        uint64_t x3BufOffset = castBufOffset;
        AscendC::LocalTensor<OutType> ubX3 =
            ubAddTensor[x3BufOffset].template ReinterpretCast<OutType>();
        LoadX3Rows(ubX3, outAlignedN);
        FuseRows(ubAddTensor, ubX3, wsRowStride, outAlignedN);
        CopyRowResultToGm(ubAddTensor, wsRowStride);
    }

    __aicore__ inline void LoadX3Rows(AscendC::LocalTensor<OutType>& ubX3, uint64_t outAlignedN)
    {
        uint64_t x3GmOffset = copyUb2GmParams_.offsetCGm;
        for (uint64_t row = 0; row < copyGm2UbParams_.mBurst; ++row) {
            uint64_t gmOff = x3GmOffset + row * n_;
            uint64_t ubOff = row * outAlignedN;
            DataCopyExtParams rowParams{1,
                static_cast<uint32_t>(aivParams_.curNL1InAiv * sizeof(OutType)), 0, 0, 0};
            AscendC::DataCopyPad(ubX3[ubOff], x3Global_[gmOff], rowParams, {false, 0, 0, 0});
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(FLAG_0);
    }

    template <typename SrcTensor>
    __aicore__ inline void FuseRows(SrcTensor& mmTensor, AscendC::LocalTensor<OutType>& ubX3,
                                    uint64_t mmRowStride, uint64_t x3RowStride)
    {
        for (uint64_t row = 0; row < copyGm2UbParams_.mBurst; ++row) {
            int64_t mmOffset = static_cast<int64_t>(row * mmRowStride);
            int64_t x3Offset = static_cast<int64_t>(row * x3RowStride);
            if constexpr (DispatchPolicy::enableAdd) {
                AscendC::Add(mmTensor[mmOffset], mmTensor[mmOffset], ubX3[x3Offset], aivParams_.curNL1InAiv);
            } else if constexpr (DispatchPolicy::enableMul) {
                AscendC::Mul(mmTensor[mmOffset], mmTensor[mmOffset], ubX3[x3Offset], aivParams_.curNL1InAiv);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(FLAG_0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(FLAG_0);
    }

    template <typename SrcTensor>
    __aicore__ inline void CopyRowResultToGm(SrcTensor& srcTensor, uint64_t rowStride)
    {
        for (uint64_t row = 0; row < copyUb2GmParams_.mLength; ++row) {
            uint64_t srcOffset = row * rowStride;
            uint64_t dstOffset = copyUb2GmParams_.offsetCGm + row * n_;
            DataCopyExtParams singleRowParams{1,
                static_cast<uint32_t>(copyUb2GmParams_.burstLen * sizeof(OutType)), 0, 0, 0};
            DataCopyPad<OutType>(cGlobal_[dstOffset], srcTensor[srcOffset], singleRowParams);
        }
    }

    __aicore__ inline void UpdateAivBasicBlock()
    {
        if (round_ < NUM_TWO) {
            aivParams_.curNL1InAiv = aivParams_.nCntIndex != (nCnt_ - 1) ? nL1_ : (n_ - (nCnt_ - 1) * nL1_);
            aivParams_.curML1InAiv = aivParams_.mCntIndex != (mCnt_ - 1) ? mL1_ : (m_ - (mCnt_ - 1) * mL1_);

            if constexpr (L0C2OutModel == MatMulL0C2Out::ND_FIXPIPE_1_2) {
                aivParams_.curAlignedNInAiv = CeilAlign(aivParams_.curNL1InAiv, AscendC::ONE_BLK_SIZE);
            } else {
                aivParams_.curAlignedNInAiv = aivParams_.curNL1InAiv;
            }
            constexpr uint64_t WS_ALIGN_ELEMS = UB_ALIGN_SIZE / sizeof(float);
            aivParams_.fusionAlignedN = CeilAlign(aivParams_.curNL1InAiv, WS_ALIGN_ELEMS);
        }
    }

    __aicore__ inline void UpdateAivBasicIndex()
    {
        uint64_t newBlockIdx = AscendC::GetBlockIdx() / (AscendC::GetTaskRation() * kCnt_);
        aivParams_.kCntIndex = AscendC::GetBlockIdx() % (AscendC::GetTaskRation() * kCnt_);
        aivParams_.indexParams = newBlockIdx;
        aivParams_.bCntIndex = newBlockIdx / (mCnt_ * nCnt_);
        uint64_t mnIndex =
            (aivParams_.indexParams + (bCnt_ * mCnt_ * nCnt_ - bCnt_ * mCnt_ * nCnt_ % usedCoreNum_)) % (mCnt_ * nCnt_);
        uint64_t mainWindow = AscendC::Std::min(MAIN_WINDOW, mCnt_);
        uint64_t mainRow = mainWindow == 0 ? 0 : mCnt_ / mainWindow - 1UL;
        uint64_t rowIdx = mainWindow == 0 ? 0 : mnIndex / nCnt_ / mainWindow;
        uint64_t tailWindow = mCnt_ - mainRow * mainWindow;
        if (rowIdx < mainRow) {
            aivParams_.nCntIndex = mainWindow == 0 ? 0 : (mnIndex / mainWindow) % nCnt_;
            aivParams_.mCntIndex = mainWindow == 0 ? 0 : rowIdx * mainWindow + mnIndex % mainWindow;
        } else {
            rowIdx = mainRow;
            uint64_t tailIndex = mnIndex - mainRow * mainWindow * nCnt_;
            aivParams_.nCntIndex = (tailIndex / tailWindow) % nCnt_;
            aivParams_.mCntIndex = mainRow * mainWindow + tailIndex % tailWindow;
        }
        if (rowIdx % NUM_TWO != 0UL) {
            aivParams_.nCntIndex = nCnt_ - aivParams_.nCntIndex - 1UL;
        }
    }

    __aicore__ inline void UpdateAivParams(uint64_t index)
    {
        mBurstBase_ = CeilAlign(CeilDiv(aivParams_.curML1InAiv, kCnt_ * AscendC::GetTaskRation()),
                      CeilDiv(UB2GM_SRCGAP_UNIT, aivParams_.curAlignedNInAiv));
        uint64_t mBurstCnt = CeilDiv(aivParams_.curML1InAiv, mBurstBase_);
        uint64_t mBurstTail = aivParams_.curML1InAiv - (mBurstCnt - 1) * mBurstBase_;

        if (aivParams_.kCntIndex < mBurstCnt) {
            copyGm2UbParams_.mBurstOri = (aivParams_.kCntIndex == mBurstCnt - 1) ? mBurstTail : mBurstBase_;
        } else {
            copyGm2UbParams_.mBurstOri = 0;
        }

        copyGm2UbParams_.kCnt = kCnt_;
        copyGm2UbParams_.mBurst = CeilDiv(copyGm2UbParams_.mBurstOri, aivMte2Num_);
        //moving out to GM.
        copyUb2GmParams_.offsetCGm = aivParams_.nCntIndex * nL1_ + aivParams_.mCntIndex * mL1_ * n_ +
                                     (aivParams_.kCntIndex * mBurstBase_ + copyGm2UbParams_.mBurst * index) * n_ +
                                     aivParams_.bCntIndex * m_ * n_;
        //moving into UB.
        copyGm2UbParams_.offsetWorkspaceGM =
            aivParams_.indexParams * kCnt_ * BLOCK_BASE_M * BLOCK_BASE_N +
            (aivParams_.kCntIndex * mBurstBase_ + copyGm2UbParams_.mBurst * index) * aivParams_.curAlignedNInAiv;
        uint64_t singleCnt = 1;
        if (index >= singleCnt) {
            copyGm2UbParams_.mBurst = 0;
        } else if (index == singleCnt - 1) {
            copyGm2UbParams_.mBurst = copyGm2UbParams_.mBurstOri - (singleCnt - 1) * copyGm2UbParams_.mBurst;
        }
        // gap of src between cur burst and next burst
        copyGm2UbParams_.burstLen = CeilAlign(copyGm2UbParams_.mBurst * aivParams_.curAlignedNInAiv, BLOCK_SIZE);
        copyGm2UbParams_.srcGap = BLOCK_BASE_M * BLOCK_BASE_N - copyGm2UbParams_.burstLen;
        // args for ub2gm
        copyUb2GmParams_.mLength = copyGm2UbParams_.mBurst;
        copyUb2GmParams_.burstLen = aivParams_.curNL1InAiv;
        copyUb2GmParams_.srcGap = aivParams_.curAlignedNInAiv - aivParams_.curNL1InAiv;
        copyUb2GmParams_.dstGap = n_ - aivParams_.curNL1InAiv;
    }

    __aicore__ inline void operator()()
    {
        Run();
    }

private:
    constexpr static uint64_t NUM_TWO = 2UL;
    constexpr static uint64_t BLOCK_BASE_N = 256UL;
    constexpr static uint64_t BLOCK_BASE_M = 256UL;
    constexpr static uint64_t MAIN_WINDOW = 4UL;
    constexpr static uint64_t UB2GM_SRCGAP_UNIT = 32UL;
    constexpr static uint64_t UB_ALIGN_SIZE = 32UL;
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
