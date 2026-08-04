/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_sub_func_store_l0c_rearrange.h
 * \brief L0C store: workspace rearrange, cast and accumulate for kernel split
 */

#ifndef CONV3D_BP_SUB_FUNC_STORE_L0C_REARRANGE_H
#define CONV3D_BP_SUB_FUNC_STORE_L0C_REARRANGE_H

#include "conv_bp_math_util.h"
#include "conv_bp_sub_func_store_l0c_kernelsplit.h"
#include "../../../../inc/macro.h"

using AscendC::DivCeil;
using AscendC::GlobalTensor;
using AscendC::LocalTensor;

namespace Convolution3DBackpropFunc {
constexpr uint8_t ONE_BLK_SHIFT_SIZE = 5;

template <class Intf>
__aicore__ inline void LoadWorkSpaceDataToUbInner(Intf* self, int64_t srcOffset, int64_t dstOffset,
                                                  const DataCopyExtParams& mte2Param)
{
    if constexpr (std::is_same<typename Intf::DstT, hifloat8_t>::value ||
                  std::is_same<typename Intf::DstT, fp8_e4m3fn_t>::value ||
                  std::is_same<typename Intf::DstT, int8_t>::value) {
        DataCopyPadExtParams<uint8_t> padParams = {false, 0, 0, 0};
        DataCopyPad<uint8_t, PaddingMode::Compact>(
            self->ctx.vecOutBuf_.template ReinterpretCast<uint8_t>()[dstOffset],
            self->ctx.l0cOutWorkspace_.template ReinterpretCast<uint8_t>()[srcOffset], mte2Param, padParams);
    } else {
        DataCopyPadExtParams<typename Intf::DstT> padParams = {false, 0, 0, 0};
        DataCopyPad<typename Intf::DstT, PaddingMode::Compact>(
            self->ctx.vecOutBuf_[dstOffset], self->ctx.l0cOutWorkspace_[srcOffset], mte2Param, padParams);
    }
}

template <class Intf>
__aicore__ inline void LoadWorkSpaceDataToUb(Intf* self, const int64_t hwSize, const uint32_t curUseN,
                                             int64_t srcOffset)
{
    self->ctx.vecOutBuf_ = self->ctx.vecBuf_.template Get<typename Intf::DstT>();
    DataCopyExtParams mte2Param;
    mte2Param.blockCount = 1;
    mte2Param.blockLen = curUseN * hwSize * sizeof(typename Intf::DstT);
    mte2Param.srcStride = 0;
    mte2Param.dstStride = 0;
    LoadWorkSpaceDataToUbInner(self, srcOffset, 0, mte2Param);
    if (self->ctx.tiling_->wk != 1 || self->ctx.tiling_->hk != 1) { // kernel=1*1 只需要搬一块
        srcOffset += hwSize * self->ctx.baseUseN_;
        int64_t dstOffset = hwSize * curUseN;
        LoadWorkSpaceDataToUbInner(self, srcOffset, dstOffset, mte2Param);
    }
    event_t eventIdMte2ToVec = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToVec);
    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToVec);
}

template <class Intf>
__aicore__ inline void Rearrange2GmForL0cToWorkSpace(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                                     uint32_t align32Byte, int64_t hwSize, int64_t dataLen,
                                                     const uint32_t crossBlockNum)
{
    int32_t loopIter = DivCeil(dataLen * sizeof(typename Intf::DstT) * 4, UB_SIZE); // 4 : UB重排需要4块相同大小区域
    int32_t baseUseN = self->ctx.baseUseN_ / loopIter; // 根据循环次数确定每次循环加载的baseUseN
    loopIter = DivCeil(self->ctx.baseUseN_, baseUseN); // 重新计算loopIter, 由baseUseN_来确定
    int32_t tailUseN = self->ctx.baseUseN_ - (loopIter - 1) * baseUseN;
    int64_t baseDataLen = baseUseN * hwSize;
    int64_t tailDataLen = tailUseN * hwSize;
    int32_t hi = DivCeil(self->ctx.tiling_->baseM, self->ctx.splitWi_);
    int64_t hwAlign = static_cast<int64_t>(AlignUpByDtype(self->ctx.splitWi_, align32Byte)) * hi *
                      self->ctx.tiling_->baseN;
    int64_t srcNOffset = GetAicBlockIdx() * hwAlign << crossBlockNum;
    int64_t dstNOffset = 0;

    event_t eventIdVecToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    for (int32_t i = 0; i < loopIter; i++) {
        if (likely(i != 0)) {
            WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        }
        int64_t curDataLen = (i == loopIter - 1) ? tailDataLen : baseDataLen;
        int32_t curUseN = (i == loopIter - 1) ? tailUseN : baseUseN;
        LoadWorkSpaceDataToUb(self, hwSize, curUseN, srcNOffset);
        if constexpr (std::is_same<typename Intf::DstT, hifloat8_t>::value ||
                      std::is_same<typename Intf::DstT, fp8_e4m3fn_t>::value ||
                      std::is_same<typename Intf::DstT, int8_t>::value) {
            InterleaveUbOutForKernelSplit<Intf, uint8_t>(self, curDataLen, crossBlockNum);
        } else {
            InterleaveUbOutForKernelSplit<Intf, typename Intf::DstT>(self, curDataLen, crossBlockNum);
        }

        SetFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
        LoadUbToGmForKernelSplit(self, output, curUseN, hwSize, dstNOffset, crossBlockNum);
        srcNOffset += baseUseN * hwSize;
        dstNOffset += baseUseN * self->ctx.diHiWi_;
        if (likely(i != loopIter - 1)) {
            SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
        }
    }
}

template <class Intf>
__aicore__ inline void Rearrange2Gm(Intf* self, const GlobalTensor<typename Intf::DstT>& output, uint8_t enAtomic = 0,
                                    bool enSequentialWrite = false)
{
    if ASCEND_IS_AIC_SHOULD_RETURN {
        return;
    }
    if (GetSubBlockIdx() > 0) {
        return;
    }
    if (!enSequentialWrite) {
        self->ctx.vecOutBuf_ = self->ctx.vecBuf_.template Get<typename Intf::DstT>();
        constexpr uint32_t crossBlockNum = 1; // 1: two corss blocks shift bit is 1, use to *2 and /2
        // UB->GM 重排数据，交叉排列
        uint64_t srcWi = (self->ctx.baseUseM_ < self->ctx.splitWi_) ? self->ctx.baseUseM_ : self->ctx.splitWi_;
        CalcCutInWIndex<Intf>(self, crossBlockNum);
        uint32_t align32Byte = 4; // 4: b16 需要对齐到16，2的4次方
        if constexpr (std::is_same<typename Intf::DstT, hifloat8_t>::value ||
                      std::is_same<typename Intf::DstT, fp8_e4m3fn_t>::value ||
                      std::is_same<typename Intf::DstT, int8_t>::value) {
            align32Byte = 5; // 5: b8 需要对齐到32，2的5次方
        }
        int64_t hwSize = AlignUpByDtype(self->ctx.headWi_ >> crossBlockNum, align32Byte) +
                         self->ctx.midHi_ * AlignUpByDtype(srcWi, align32Byte) +
                         AlignUpByDtype(self->ctx.tailWi_ >> crossBlockNum, align32Byte);
        int64_t dataLen = hwSize * self->ctx.baseUseN_;
        if (self->ctx.kSUseWorkSpace_) {
            Rearrange2GmForL0cToWorkSpace(self, output, align32Byte, hwSize, dataLen, crossBlockNum);
        } else {
            if constexpr (std::is_same<typename Intf::DstT, hifloat8_t>::value ||
                          std::is_same<typename Intf::DstT, fp8_e4m3fn_t>::value ||
                          std::is_same<typename Intf::DstT, int8_t>::value) {
                InterleaveUbOutForKernelSplit<Intf, uint8_t>(self, dataLen, crossBlockNum);
            } else {
                InterleaveUbOutForKernelSplit<Intf, typename Intf::DstT>(self, dataLen, crossBlockNum);
            }

            event_t eventIdVecToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
            LoadUbToGmForKernelSplit(self, output, self->ctx.baseUseN_, hwSize, 0, crossBlockNum);
        }
    }
}

template <class Intf>
__aicore__ inline void DataCopyCastVecToOutput(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                               uint32_t dinIdx = 0, uint32_t mOffsetInOutput = 0, uint32_t curSegM = 0)
{
    uint64_t dstOffset = 0;
    DataCopyExtParams mte3Param;
    // for Split K
    if (self->ctx.useUbAccumForSplitK_) {
        uint32_t segM = (curSegM > 0) ? curSegM : static_cast<uint32_t>(self->ctx.realMSize_);
        if constexpr (Intf::Config::dType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
            // UB->GM: NCDHW
            dstOffset = static_cast<uint64_t>(self->ctx.curNIdx_) * self->ctx.tiling_->baseN *
                            self->ctx.diHiWi_ +                                                         // cin offset
                        (static_cast<uint64_t>(self->ctx.curDinStartIdx_) + dinIdx) * self->ctx.hiWi_ + // di offset
                        static_cast<uint64_t>(self->ctx.curMIdx_) * self->ctx.tiling_->baseM +
                        mOffsetInOutput; // hi&wi offset
            mte3Param.blockCount = self->ctx.baseUseN_;
            mte3Param.blockLen = segM * sizeof(typename Intf::DstT);
            mte3Param.srcStride = 0;
            mte3Param.dstStride = self->ctx.diHiWi_ * sizeof(typename Intf::DstT) - mte3Param.blockLen;
        } else if constexpr (Intf::Config::dType::format == Convolution3DBackprop::CubeFormat::NDHWC) {
            // UB->GM: NDHWC
            dstOffset = static_cast<uint64_t>(self->ctx.curNIdx_) * self->ctx.tiling_->baseN + // cin offset
                        (static_cast<uint64_t>(self->ctx.curDinStartIdx_) + dinIdx) * self->ctx.hiWi_ *
                            self->ctx.tiling_->cin + // di offset
                        (static_cast<uint64_t>(self->ctx.curMIdx_) * self->ctx.tiling_->baseM + mOffsetInOutput) *
                            self->ctx.tiling_->cin; // hi&wi offset
            mte3Param.blockCount = segM;
            mte3Param.blockLen = self->ctx.baseUseN_ * sizeof(typename Intf::DstT);
            mte3Param.srcStride = 0;
            mte3Param.dstStride = self->ctx.tiling_->cin * sizeof(typename Intf::DstT) - mte3Param.blockLen;
        }
    }
    // deprecated: for Split Dk
    if (self->ctx.enableSplitDk_) {
        dstOffset = static_cast<uint64_t>(self->ctx.curNIdx_) * self->ctx.tiling_->baseN * self->ctx.diHiWi_ +
                    static_cast<uint64_t>(self->ctx.curDinIdx_) * self->ctx.hiWi_ +
                    static_cast<uint64_t>(self->ctx.curMIdx_) * self->ctx.tiling_->baseM;
        mte3Param.blockCount = self->ctx.baseUseN_;
        mte3Param.blockLen = self->ctx.baseUseM_ * sizeof(typename Intf::DstT);
        mte3Param.srcStride = 0;
        mte3Param.dstStride = self->ctx.diHiWi_ * sizeof(typename Intf::DstT) - mte3Param.blockLen;
    }

#if !__FIXED_POINT_ONLY_CUBE_TO_L0C__
    if constexpr (std::is_same<typename Intf::L0cT, int32_t>::value) {
        DataCopyPad<typename Intf::DstT, PaddingMode::Compact>(
            output[dstOffset], self->ctx.castVecTensor_.template ReinterpretCast<typename Intf::DstT>(), mte3Param);
    } else {
        DataCopyPad<typename Intf::DstT, PaddingMode::Compact>(
            output[dstOffset], self->ctx.castVecTensor_.template ReinterpretCast<typename Intf::SrcT>(), mte3Param);
    }
#endif
}

template <class Intf>
__aicore__ inline void CastToDstType(Intf* self, const GlobalTensor<typename Intf::DstT>& output, uint8_t enAtomic = 0,
                                     bool enSequentialWrite = false)
{
    if ASCEND_IS_AIC_SHOULD_RETURN {
        return;
    }
    if (GetSubBlockIdx() > 0) {
        return;
    }
    // 单核切Dk时Iterate接口里DinIdx会超出范围，跳过
    if (self->ctx.curDinIdx_ >= self->ctx.curDinStartIdx_ + self->ctx.singleShapeDin_) {
        return;
    }
    if (!enSequentialWrite) {
        // workspace格式: D singleCoreCin/baseN singleCoreM/baseM baseN baseM
        uint64_t singleCoreCinAlignBaseN = AlignUp(self->ctx.tiling_->singleCoreCin, self->ctx.tiling_->baseN);
        uint64_t singleCoreMAlignBaseM = AlignUp(self->ctx.tiling_->singleCoreM, self->ctx.tiling_->baseM);
        uint64_t singleCoreWorkspaceSize = singleCoreCinAlignBaseN * singleCoreMAlignBaseM *
                                           self->ctx.tiling_->singleCoreDin;
        int64_t srcOffset = (self->ctx.curDinIdx_ - self->ctx.curDinStartIdx_) * singleCoreCinAlignBaseN *
                                singleCoreMAlignBaseM +
                            self->ctx.curNIdx_ * self->ctx.tiling_->baseN * singleCoreMAlignBaseM +
                            self->ctx.curMIdx_ * self->ctx.tiling_->baseN * self->ctx.tiling_->baseM +
                            GetAicBlockIdx() * singleCoreWorkspaceSize;
        self->ctx.castVecTensor_ = self->ctx.vecBuf_.template Get<float>();
        DataCopyExtParams mte2Param;
        mte2Param.blockCount = 1;
        mte2Param.blockLen = self->ctx.baseUseM_ * self->ctx.baseUseN_ * sizeof(float);
        mte2Param.srcStride = 0;
        mte2Param.dstStride = 0;
        DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        DataCopyPad<float, PaddingMode::Compact>(self->ctx.castVecTensor_, self->ctx.l0cOutGm_[srcOffset], mte2Param,
                                                 padParams);

        event_t eventIdMte2ToVec = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToVec);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToVec);

        // fp32 cast to Dst Type
        Cast(self->ctx.castVecTensor_.template ReinterpretCast<typename Intf::SrcT>(), self->ctx.castVecTensor_,
             RoundMode::CAST_RINT, self->ctx.baseUseM_ * self->ctx.baseUseN_);

        event_t eventIdVecToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
        DataCopyCastVecToOutput(self, output);
    }
}

template <class Intf>
__aicore__ inline void MoveFromUsrSpaceToUbCast(Intf* self, const GlobalTensor<typename Intf::DstT>& output)
{
    // 计算workspace中当前核切片的偏移
    // workspace格式: [Din][singleCoreCinAlignBaseN][singleCoreMAlignBaseM]
    uint64_t singleCoreCinAlignBaseN = AlignUp(self->ctx.tiling_->singleCoreCin, self->ctx.tiling_->baseN);
    uint64_t singleCoreMAlignBaseM = AlignUp(self->ctx.tiling_->singleCoreM, self->ctx.tiling_->baseM);
    uint64_t singleCoreWorkspaceSize = singleCoreCinAlignBaseN * singleCoreMAlignBaseM *
                                       self->ctx.tiling_->singleCoreDin;
    uint64_t coreOffset = GetAicBlockIdx() * singleCoreWorkspaceSize;
    uint64_t dinStride = singleCoreCinAlignBaseN * singleCoreMAlignBaseM;

    // 获取UB cast缓冲区
    self->ctx.castVecTensor_ = self->ctx.vecBuf_.template Get<float>();

    uint32_t totalM = static_cast<uint32_t>(self->ctx.realMSize_);
    uint32_t baseM = self->ctx.tiling_->baseM;

    event_t eventIdMte2ToVec = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    event_t eventIdVecToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    DataCopyPadExtParams<float> padParams{false, 0, 0, 0};

    bool isFirstSeg = true;
    // note: singleCoreDin在inner product tiling中设置为1，为后续拓展din维度保留din循环
    for (uint32_t dinIdx = 0; dinIdx < self->ctx.singleShapeDin_; dinIdx++) {
        uint64_t dinSrcOffset = coreOffset + static_cast<uint64_t>(dinIdx) * dinStride;
        for (uint32_t mSegIdx = 0; mSegIdx < totalM; mSegIdx += baseM) {
            uint32_t curSegM = (totalM - mSegIdx < baseM) ? (totalM - mSegIdx) : baseM;
            uint64_t srcOffset = dinSrcOffset + static_cast<uint64_t>(mSegIdx) * self->ctx.baseUseN_;

            if (!isFirstSeg) {
                WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            }

            // workspace → UB
            DataCopyExtParams mte2Param;
            mte2Param.blockCount = 1;
            mte2Param.blockLen = curSegM * self->ctx.baseUseN_ * sizeof(float);
            mte2Param.srcStride = 0;
            mte2Param.dstStride = 0;
            DataCopyPad<float, PaddingMode::Compact>(self->ctx.castVecTensor_, self->ctx.l0cOutGm_[srcOffset],
                                                     mte2Param, padParams);

            SetFlag<HardEvent::MTE2_V>(eventIdMte2ToVec);
            WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToVec);

            // fp32 → DstT cast
            Cast(self->ctx.castVecTensor_.template ReinterpretCast<typename Intf::SrcT>(), self->ctx.castVecTensor_,
                 std::is_same<typename Intf::DstT, hifloat8_t>::value ? RoundMode::CAST_ROUND : RoundMode::CAST_RINT,
                 curSegM * self->ctx.baseUseN_);

            SetFlag<HardEvent::V_MTE3>(eventIdVecToMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVecToMte3);

            // UB → output
            DataCopyCastVecToOutput<Intf>(self, output, dinIdx, mSegIdx, curSegM);

            bool isLastSeg = (dinIdx + 1 == self->ctx.singleShapeDin_) && (mSegIdx + curSegM >= totalM);
            if (!isLastSeg) {
                SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            }
            isFirstSeg = false;
        }
    }
}

template <class Intf>
__aicore__ inline void AccumulateSegmentOnWorkspace(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                                    bool enSequentialWrite = false)
{
    if ASCEND_IS_AIC_SHOULD_RETURN {
        return;
    }

    if (GetSubBlockIdx() > 0) {
        return;
    }

    if (enSequentialWrite) {
        return;
    }

    MoveFromUsrSpaceToUbCast<Intf>(self, output);
}

} // namespace Convolution3DBackpropFunc

#endif
