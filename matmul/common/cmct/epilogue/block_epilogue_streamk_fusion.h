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
#include "../utils/device_utils.h"
#include "../utils/status_utils.h"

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

    AscendC::GlobalTensor<OutType> cGlobal_;
    AscendC::GlobalTensor<WorkspaceType> workspaceGlobal_;
    AscendC::GlobalTensor<OutType> x3Global_;

    uint64_t m_ = 0;
    uint64_t n_ = 0;
    uint64_t mL1_ = 0;
    uint64_t nL1_ = 0;
    uint64_t mCnt_ = 0;
    uint64_t nCnt_ = 0;
    uint64_t kCnt_ = 0;
    uint64_t bCnt_ = 0;
    uint64_t round_ = 1;
    uint64_t usedCoreNum_ = 0;
    uint64_t aivMte2Num_ = 0;

    constexpr static uint16_t ZERO_FLAG = 0;

    struct AivParams {
        uint64_t indexParams = 0;
        uint64_t mCntIndex = 0;
        uint64_t nCntIndex = 0;
        uint64_t kCntIndex = 0;
        uint64_t bCntIndex = 0;
        uint64_t curML1InAiv = 0;
        uint64_t curNL1InAiv = 0;
        uint64_t curAlignedNInAiv = 0;
    };
    AivParams aivParams_;

    uint64_t mBurstBase_ = 0;

    struct CopyGm2UbParams {
        uint64_t offsetWorkspaceGM = 0;
        uint64_t kCnt = 0;
        uint64_t mBurstOri = 0;
        uint64_t mBurst = 0;
        uint64_t burstLen = 0;
        uint64_t srcGap = 0;
    };
    CopyGm2UbParams copyGm2UbParams_;

    struct CopyUb2GmParams {
        uint64_t offsetCGm = 0;
        uint64_t mLength = 0;
        uint64_t burstLen = 0;
        uint64_t dstGap = 0;
        uint64_t srcGap = 0;
    };
    CopyUb2GmParams copyUb2GmParams_;

    __aicore__ inline void Init(Params const& params, BlockShape blockShapeInAiv, BlockShape tileL1ShapeInAiv,
                                BlockCoord coordInAiv, uint64_t usedCoreNum, bool checkIsSkScene)
    {
        m_ = Get<MNK_M>(blockShapeInAiv);
        n_ = Get<MNK_N>(blockShapeInAiv);
        mL1_ = Get<MNK_M>(tileL1ShapeInAiv);
        nL1_ = Get<MNK_N>(tileL1ShapeInAiv);
        mCnt_ = Get<MNK_M>(coordInAiv);
        nCnt_ = Get<MNK_N>(coordInAiv);
        kCnt_ = Get<MNK_K>(coordInAiv);
        bCnt_ = Get<MNK_B>(coordInAiv);
        usedCoreNum_ = usedCoreNum;
        aivMte2Num_ = checkIsSkScene ? AscendC::GetTaskRation() : AscendC::BLOCK_CUBE;
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ OutType*>(params.cGmAddr));
        workspaceGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ WorkspaceType*>(params.workspaceGmAddr));
        x3Global_.SetGlobalBuffer(reinterpret_cast<__gm__ OutType*>(params.x3GmAddr));
        ICachePreLoad(NUM_TWO);
        if (!checkIsSkScene) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ZERO_FLAG);
        }
    }

    __aicore__ inline void Run()
    {
        UpdateAivBasicIndex();
        UpdateAivBasicBlock();
        for (uint64_t index = 0; index < aivMte2Num_; ++index) {
            UpdateAivParams(index);
            LocalTensor<float> ubAddTensor{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
            DataCopyExtParams dataCopyExtParams{static_cast<uint16_t>(copyGm2UbParams_.kCnt),
                                                static_cast<uint32_t>(copyGm2UbParams_.burstLen * sizeof(float)),
                                                static_cast<uint32_t>(copyGm2UbParams_.srcGap * sizeof(float)),
                                                0, 0};
            if (copyGm2UbParams_.mBurst == 0) {
                return;
            }
            DataCopyPad<float>(ubAddTensor, workspaceGlobal_[copyGm2UbParams_.offsetWorkspaceGM], dataCopyExtParams,
                               {false, 0, 0, 0});
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);

            for (uint64_t i = 1; i < copyGm2UbParams_.kCnt; ++i) {
                Add(ubAddTensor, ubAddTensor, ubAddTensor[i * copyGm2UbParams_.burstLen],
                    copyGm2UbParams_.burstLen);
            }

            uint64_t fusionElemCnt = copyGm2UbParams_.mBurst * aivParams_.curAlignedNInAiv;
            uint64_t fusionBufOffset = copyGm2UbParams_.kCnt * copyGm2UbParams_.burstLen;
            if constexpr (!AscendC::IsSameType<OutType, float>::value) {
                // Keep the matmul result in fp32 during add/mul, then cast back once before write-out.
                AscendC::LocalTensor<OutType> ubX3Raw =
                    ubAddTensor[fusionBufOffset].template ReinterpretCast<OutType>();
                uint64_t x3GmOffset = copyUb2GmParams_.offsetCGm;
                uint32_t x3BytesPerRow = static_cast<uint32_t>(aivParams_.curNL1InAiv * sizeof(OutType));
                uint32_t x3ElemsPerRow = CeilAlign(x3BytesPerRow, UB_ALIGN_SIZE) / sizeof(OutType);
                AscendC::LocalTensor<float> ubX3Cast =
                    ubX3Raw[x3ElemsPerRow].template ReinterpretCast<float>();
                AscendC::DataCopyExtParams x3CopyParams{1, x3BytesPerRow, 0, 0, 0};

                for (uint64_t row = 0; row < copyGm2UbParams_.mBurst; ++row) {
                    uint64_t rowGmOffset = x3GmOffset + row * n_;
                    int64_t mmOffset = static_cast<int64_t>(row * aivParams_.curAlignedNInAiv);
                    AscendC::DataCopyPad(ubX3Raw, x3Global_[rowGmOffset], x3CopyParams, {false, 0, 0, 0});
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
                    Cast(ubX3Cast, ubX3Raw, RoundMode::CAST_RINT, aivParams_.curNL1InAiv);
                    AscendC::PipeBarrier<PIPE_V>();
                    if constexpr (DispatchPolicy::enableAdd) {
                        AscendC::Add(
                            ubAddTensor[mmOffset], ubAddTensor[mmOffset], ubX3Cast, aivParams_.curNL1InAiv);
                    } else if constexpr (DispatchPolicy::enableMul) {
                        AscendC::Mul(
                            ubAddTensor[mmOffset], ubAddTensor[mmOffset], ubX3Cast, aivParams_.curNL1InAiv);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }

                AscendC::LocalTensor<OutType> ubCastDst =
                    ubAddTensor[fusionBufOffset].template ReinterpretCast<OutType>();
                Cast(ubCastDst, ubAddTensor, RoundMode::CAST_RINT, fusionElemCnt);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ZERO_FLAG);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ZERO_FLAG);
                if constexpr (DispatchPolicy::fixpOpti_ == MatMulL0C2Out::ND_FIXPIPE_1_2) {
                    for (uint64_t row = 0; row < copyUb2GmParams_.mLength; ++row) {
                        uint64_t srcOffset = row * aivParams_.curAlignedNInAiv;
                        uint64_t dstOffset = copyUb2GmParams_.offsetCGm + row * n_;
                        DataCopyExtParams singleRowParams{
                            1, static_cast<uint32_t>(copyUb2GmParams_.burstLen * sizeof(OutType)), 0, 0, 0};
                        DataCopyPad<OutType>(cGlobal_[dstOffset], ubCastDst[srcOffset], singleRowParams);
                    }
                } else {
                    DataCopyExtParams ub2gmExtParams{static_cast<uint16_t>(copyUb2GmParams_.mLength),
                                                     static_cast<uint32_t>(copyUb2GmParams_.burstLen * sizeof(OutType)),
                                                     static_cast<uint32_t>(
                                                         copyUb2GmParams_.srcGap * sizeof(OutType) / UB2GM_SRCGAP_UNIT),
                                                     static_cast<uint32_t>(copyUb2GmParams_.dstGap * sizeof(OutType)),
                                                     0};
                    DataCopyPad<OutType, PaddingMode::Compact>(
                        cGlobal_[copyUb2GmParams_.offsetCGm], ubCastDst, ub2gmExtParams);
                }
            } else {
                AscendC::LocalTensor<OutType> ubX3 =
                    ubAddTensor[fusionBufOffset].template ReinterpretCast<OutType>();
                uint64_t x3GmOffset = copyUb2GmParams_.offsetCGm;
                uint32_t x3BytesPerRow = static_cast<uint32_t>(aivParams_.curNL1InAiv * sizeof(OutType));
                uint32_t x3ElemsPerRow = CeilAlign(x3BytesPerRow, UB_ALIGN_SIZE) / sizeof(OutType);
                AscendC::DataCopyExtParams x3CopyParams{static_cast<uint16_t>(copyGm2UbParams_.mBurst),
                                                        x3BytesPerRow,
                                                        static_cast<uint32_t>(
                                                            (n_ - aivParams_.curNL1InAiv) * sizeof(OutType)),
                                                        0,
                                                        0};
                AscendC::DataCopyPad(ubX3, x3Global_[x3GmOffset], x3CopyParams, {false, 0, 0, 0});
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ZERO_FLAG);

                for (uint64_t row = 0; row < copyGm2UbParams_.mBurst; ++row) {
                    int64_t mmOffset = static_cast<int64_t>(row * aivParams_.curAlignedNInAiv);
                    int64_t x3Offset = static_cast<int64_t>(row * x3ElemsPerRow);
                    if constexpr (DispatchPolicy::enableAdd) {
                        AscendC::Add(
                            ubAddTensor[mmOffset], ubAddTensor[mmOffset], ubX3[x3Offset], aivParams_.curNL1InAiv);
                    } else if constexpr (DispatchPolicy::enableMul) {
                        AscendC::Mul(
                            ubAddTensor[mmOffset], ubAddTensor[mmOffset], ubX3[x3Offset], aivParams_.curNL1InAiv);
                    }
                }
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ZERO_FLAG);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ZERO_FLAG);
                if constexpr (DispatchPolicy::fixpOpti_ == MatMulL0C2Out::ND_FIXPIPE_1_2) {
                    for (uint64_t row = 0; row < copyUb2GmParams_.mLength; ++row) {
                        uint64_t srcOffset = row * aivParams_.curAlignedNInAiv;
                        uint64_t dstOffset = copyUb2GmParams_.offsetCGm + row * n_;
                        DataCopyExtParams singleRowParams{
                            1, static_cast<uint32_t>(copyUb2GmParams_.burstLen * sizeof(OutType)), 0, 0, 0};
                        DataCopyPad<OutType>(cGlobal_[dstOffset], ubAddTensor[srcOffset], singleRowParams);
                    }
                } else {
                    DataCopyExtParams ub2gmExtParams{static_cast<uint16_t>(copyUb2GmParams_.mLength),
                                                     static_cast<uint32_t>(copyUb2GmParams_.burstLen * sizeof(OutType)),
                                                     static_cast<uint32_t>(
                                                         copyUb2GmParams_.srcGap * sizeof(OutType) / UB2GM_SRCGAP_UNIT),
                                                     static_cast<uint32_t>(copyUb2GmParams_.dstGap * sizeof(OutType)),
                                                     0};
                    DataCopyPad<OutType, PaddingMode::Compact>(
                        cGlobal_[copyUb2GmParams_.offsetCGm], ubAddTensor, ub2gmExtParams);
                }
            }
        }
    }

    __aicore__ inline void UpdateAivBasicIndex()
    {
        uint64_t newBlockIdx = AscendC::GetBlockIdx() / (AscendC::GetTaskRation() * kCnt_);
        aivParams_.kCntIndex = AscendC::GetBlockIdx() % (AscendC::GetTaskRation() * kCnt_);
        aivParams_.bCntIndex = newBlockIdx / (mCnt_ * nCnt_);
        aivParams_.indexParams = newBlockIdx;
        uint64_t mnIndex =
            (aivParams_.indexParams + (bCnt_ * mCnt_ * nCnt_ - bCnt_ * mCnt_ * nCnt_ % usedCoreNum_)) % (mCnt_ * nCnt_);
        uint64_t mainWindow = AscendC::Std::min(MAIN_WINDOW, mCnt_);
        uint64_t mainRow = mCnt_ / mainWindow - 1UL;
        uint64_t tailWindow = mCnt_ - mainRow * mainWindow;
        uint64_t rowIdx = mnIndex / nCnt_ / mainWindow;
        if (rowIdx < mainRow) {
            aivParams_.mCntIndex = rowIdx * mainWindow + mnIndex % mainWindow;
            aivParams_.nCntIndex = (mnIndex / mainWindow) % nCnt_;
        } else {
            rowIdx = mainRow;
            uint64_t tailIndex = mnIndex - mainRow * mainWindow * nCnt_;
            aivParams_.mCntIndex = mainRow * mainWindow + tailIndex % tailWindow;
            aivParams_.nCntIndex = (tailIndex / tailWindow) % nCnt_;
        }
        if (rowIdx % NUM_TWO != 0UL) {
            aivParams_.nCntIndex = nCnt_ - 1UL - aivParams_.nCntIndex;
        }
    }

    __aicore__ inline void UpdateAivBasicBlock()
    {
        if (round_ < NUM_TWO) {
            aivParams_.curML1InAiv = aivParams_.mCntIndex != (mCnt_ - 1) ? mL1_ : (m_ - (mCnt_ - 1) * mL1_);
            aivParams_.curNL1InAiv = aivParams_.nCntIndex != (nCnt_ - 1) ? nL1_ : (n_ - (nCnt_ - 1) * nL1_);
            if constexpr (DispatchPolicy::fixpOpti_ == MatMulL0C2Out::ND_FIXPIPE_1_2) {
                aivParams_.curAlignedNInAiv = CeilAlign(aivParams_.curNL1InAiv, AscendC::ONE_BLK_SIZE);
            } else {
                aivParams_.curAlignedNInAiv = aivParams_.curNL1InAiv;
            }
        }
    }

    __aicore__ inline void UpdateAivParams(uint64_t index)
    {
        mBurstBase_ = CeilAlign(CeilDiv(aivParams_.curML1InAiv, kCnt_ * AscendC::GetTaskRation()),
                                CeilDiv(UB2GM_SRCGAP_UNIT, aivParams_.curAlignedNInAiv));
        uint64_t mBurstCnt = CeilDiv(aivParams_.curML1InAiv, mBurstBase_);
        uint64_t mBurstTail = aivParams_.curML1InAiv - (mBurstCnt - 1) * mBurstBase_;
        if (aivParams_.kCntIndex >= mBurstCnt) {
            copyGm2UbParams_.mBurstOri = 0;
        } else {
            copyGm2UbParams_.mBurstOri = (aivParams_.kCntIndex == mBurstCnt - 1) ? mBurstTail : mBurstBase_;
        }

        copyGm2UbParams_.kCnt = kCnt_;
        copyGm2UbParams_.mBurst = CeilDiv(copyGm2UbParams_.mBurstOri, aivMte2Num_);
        copyGm2UbParams_.offsetWorkspaceGM =
            aivParams_.indexParams * kCnt_ * BLOCK_BASE_M * BLOCK_BASE_N +
            (aivParams_.kCntIndex * mBurstBase_ + copyGm2UbParams_.mBurst * index) * aivParams_.curAlignedNInAiv;
        copyUb2GmParams_.offsetCGm = aivParams_.nCntIndex * nL1_ + aivParams_.mCntIndex * mL1_ * n_ +
                                     (aivParams_.kCntIndex * mBurstBase_ + copyGm2UbParams_.mBurst * index) * n_ +
                                     aivParams_.bCntIndex * m_ * n_;
        uint64_t singleCnt = 1;
        if (index == singleCnt - 1) {
            copyGm2UbParams_.mBurst = copyGm2UbParams_.mBurstOri - (singleCnt - 1) * copyGm2UbParams_.mBurst;
        } else if (index >= singleCnt) {
            copyGm2UbParams_.mBurst = 0;
        }
        copyGm2UbParams_.burstLen = CeilAlign(copyGm2UbParams_.mBurst * aivParams_.curAlignedNInAiv, BLOCK_SIZE);
        copyGm2UbParams_.srcGap = BLOCK_BASE_M * BLOCK_BASE_N - copyGm2UbParams_.burstLen;

        copyUb2GmParams_.mLength = copyGm2UbParams_.mBurst;
        copyUb2GmParams_.burstLen = aivParams_.curNL1InAiv;
        copyUb2GmParams_.dstGap = n_ - aivParams_.curNL1InAiv;
        copyUb2GmParams_.srcGap = aivParams_.curAlignedNInAiv - aivParams_.curNL1InAiv;
    }

    __aicore__ inline void operator()()
    {
        Run();
    }

private:
    constexpr static uint64_t BLOCK_BASE_M = 256UL;
    constexpr static uint64_t BLOCK_BASE_N = 256UL;
    constexpr static uint64_t NUM_TWO = 2UL;
    constexpr static uint64_t MAIN_WINDOW = 4UL;
    constexpr static uint64_t UB2GM_SRCGAP_UNIT = 32UL;
};
} // namespace Block
} // namespace Gemm
} // namespace Cmct
