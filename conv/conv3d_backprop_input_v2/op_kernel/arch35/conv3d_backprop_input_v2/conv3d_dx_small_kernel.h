/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV3D_BACKPROP_INPUT_SMALL_KERNEL_ADVANCE_H
#define CONV3D_BACKPROP_INPUT_SMALL_KERNEL_ADVANCE_H

#include "conv3d_dx_rowc_block.h"

namespace AscendC {

constexpr uint32_t L0A_SIZE = 65536;
constexpr uint32_t L0B_SIZE = 65536;
constexpr uint32_t CONV3D_DX_SMALL_AL0_BUF_BYTES = L0A_SIZE / 2;
constexpr uint32_t CONV3D_DX_SMALL_BL0_BUF_BYTES = L0B_SIZE / 2;

template <typename filterType, int filterFormat, typename dedyType, int dedyFormat, typename yType, int yFormat,
    typename biasType, int biasFormat, uint8_t b2Condition, uint8_t kernelSplitMode, uint8_t groupMode,
    uint8_t b1Condition = TPL_GM_TO_L1, bool enableC04Flag = false, typename scaleType = uint64_t,
    int scaleFormat = FORMAT_MAX>
class Conv3dDxSmallKernel {
public:
    using L0cT = typename Convolution3DBackprop::GetDstType<dedyType>::Type;

    __aicore__ inline Conv3dDxSmallKernel() {}

    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR dedy, GM_ADDR y, GM_ADDR workSpace,
        const conv_bp_v2_kernel::Conv3DBackpropInputV2TilingData *tilingData, GM_ADDR bias = nullptr,
        GM_ADDR scale = nullptr)
    {
        (void)workSpace;
        hasBias_ = bias != nullptr;
        InitSmallTiling(tilingData);
        filterGm_.SetGlobalBuffer((__gm__ filterType *)filter);
        dedyGm_.SetGlobalBuffer((__gm__ dedyType *)dedy);
        yGm_.SetGlobalBuffer((__gm__ yType *)y);
        if (unlikely(hasBias_)) {
            biasGm_.SetGlobalBuffer((__gm__ biasType *)bias);
        }
        if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            scaleGm_.SetGlobalBuffer((__gm__ scaleType *)scale);
        }
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }

        if (GetAicBlockIdx() >= usedCoreNum_) {
            return;
        }

        CalSmallBlock();
    }

private:
    const conv_bp_v2_kernel::TConv3DInputV2Tiling* tiling_ = nullptr;
    GlobalTensor<filterType> filterGm_;
    GlobalTensor<dedyType> dedyGm_;
    GlobalTensor<yType> yGm_;
    GlobalTensor<biasType> biasGm_;
    GlobalTensor<scaleType> scaleGm_;

    bool hasBias_ = false;
    uint64_t hiWi_ = 0;
    uint64_t diHiWi_ = 0;
    uint64_t hoWo_ = 0;
    uint64_t doHoWo_ = 0;
    uint64_t hkWk_ = 0;
    uint64_t mCnt_ = 0;
    uint64_t nCnt_ = 0;
    uint64_t usedCoreNum_ = 0;
    uint64_t calRound_ = 0;
    uint64_t tailCnt_ = 0;
    uint32_t coutAlign_ = 0;
    uint32_t kTotal_ = 0;
    uint32_t kIter_ = 0;
    uint32_t lastKIter_ = 0;
    uint32_t a1ElemCount_ = 0;
    uint32_t b1OffBytes_ = 0;
    uint32_t b1ElemCount_ = 0;
    uint32_t biasL1OffBytes_ = 0;
    uint32_t scaleL1OffBytes_ = 0;
    uint32_t cin_ = 0;
    uint32_t cout_ = 0;
    uint32_t singleCoreCin_ = 0;
    uint32_t singleCoreM_ = 0;
    uint32_t singleCoreCinAlign_ = 0;
    uint32_t singleCoreMAlign_ = 0;
    uint32_t singleCoreBlockBaseN_ = 0;
    uint32_t baseK_ = 0;
    uint32_t kTail_ = 0;
    uint32_t baseKStep_ = 0;
    uint32_t kTailStep_ = 0;
    uint32_t c0_ = 0;
    uint32_t c0BitsB_ = 0;
    uint32_t blockSizeB_ = 0;
    uint32_t hkWk32_ = 0;
    uint32_t wk_ = 0;
    uint32_t hk_ = 0;
    uint32_t filterSizeW_ = 0;
    uint32_t filterSizeH_ = 0;
    uint32_t ho_ = 0;
    uint32_t wo_ = 0;
    uint32_t dilationW_ = 0;
    uint32_t dilationH_ = 0;
    uint8_t backpropPadLeft_ = 0;
    uint8_t backpropPadRight_ = 0;
    uint8_t backpropPadUp_ = 0;
    uint8_t smallFixpipeQuantPre_ = static_cast<uint8_t>(conv_bp_v2_kernel::SmallFixpipeQuantPre::NO_QUANT);
    uint64_t smallFixpipeDeqScalar_ = 0;
    bool smallFixpipeUseScalarScale_ = false;
    bool vectorQuant_ = false;

    __aicore__ inline void InitSmallTiling(
        const conv_bp_v2_kernel::Conv3DBackpropInputV2TilingData *tilingData)
    {
        tiling_ = &tilingData->conv3DDxTiling;
        hiWi_ = tiling_->smallHiWi;
        diHiWi_ = tiling_->smallDiHiWi;
        hoWo_ = tiling_->smallHoWo;
        doHoWo_ = tiling_->smallDoHoWo;
        hkWk_ = tiling_->smallHkWk;
        mCnt_ = tiling_->smallMCnt;
        nCnt_ = tiling_->smallNCnt;
        usedCoreNum_ = tiling_->smallUsedCoreNum;
        calRound_ = tiling_->smallCalRound;
        tailCnt_ = tiling_->smallTailCnt;
        coutAlign_ = tiling_->smallCoutAlign;
        kTotal_ = tiling_->smallKTotal;
        kIter_ = tiling_->smallKIter;
        lastKIter_ = kIter_ == 0 ? 0 : kIter_ - 1;
        a1ElemCount_ = tiling_->smallA1ElemCount;
        b1OffBytes_ = tiling_->smallB1OffBytes;
        b1ElemCount_ = tiling_->smallB1ElemCount;
        cin_ = tiling_->cin;
        cout_ = tiling_->cout;
        singleCoreCin_ = tiling_->singleCoreCin;
        singleCoreM_ = static_cast<uint32_t>(tiling_->singleCoreM);
        singleCoreCinAlign_ = Convolution3DBackpropFunc::AlignUp16(singleCoreCin_);
        singleCoreMAlign_ = Convolution3DBackpropFunc::AlignUp16(singleCoreM_);
        singleCoreBlockBaseN_ = DivCeil(singleCoreCinAlign_, 16);
        baseK_ = tiling_->baseK;
        kTail_ = kIter_ == 0 ? 0 : kTotal_ - (kIter_ - 1) * baseK_;
        c0_ = tiling_->c0;
        c0BitsB_ = tiling_->c0BitsB;
        baseKStep_ = DivCeil(baseK_, c0_);
        kTailStep_ = DivCeil(kTail_, c0_);
        blockSizeB_ = c0_ << 4;
        wk_ = tiling_->wk;
        hk_ = tiling_->hk;
        hkWk32_ = static_cast<uint32_t>(hkWk_);
        filterSizeW_ = (wk_ >> 8) & 255;
        filterSizeH_ = (hk_ >> 8) & 255;
        ho_ = tiling_->ho;
        wo_ = tiling_->wo;
        dilationW_ = tiling_->dilationW;
        dilationH_ = tiling_->dilationH;
        backpropPadLeft_ = static_cast<uint8_t>(tiling_->backpropPadLeft);
        backpropPadRight_ = static_cast<uint8_t>(tiling_->backpropPadRight);
        backpropPadUp_ = static_cast<uint8_t>(tiling_->backpropPadUp);
        smallFixpipeQuantPre_ = tiling_->smallFixpipeQuantPre;
        smallFixpipeDeqScalar_ = tiling_->smallFixpipeDeqScalar;
        smallFixpipeUseScalarScale_ = tiling_->smallFixpipeUseScalarScale != 0;
        vectorQuant_ = smallFixpipeQuantPre_ ==
            static_cast<uint8_t>(conv_bp_v2_kernel::SmallFixpipeQuantPre::VDEQF16) ||
            smallFixpipeQuantPre_ == static_cast<uint8_t>(conv_bp_v2_kernel::SmallFixpipeQuantPre::VREQ8);
        uint32_t afterB1 = b1OffBytes_ + b1ElemCount_ * sizeof(filterType);
        biasL1OffBytes_ = (afterB1 + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE;
        uint32_t afterBias = hasBias_ ? biasL1OffBytes_ + singleCoreCin_ * sizeof(biasType) : biasL1OffBytes_;
        scaleL1OffBytes_ = (afterBias + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE;
    }

    __aicore__ inline void CalSmallBlock()
    {
        uint64_t blockIdx = GetAicBlockIdx();
        uint64_t curRound = calRound_;
        if (blockIdx < tailCnt_) {
            ++curRound;
        }

        uint64_t basicIdx = blockIdx;
        for (uint64_t roundIdx = 0; roundIdx < curRound; ++roundIdx) {
            uint32_t batchIdx = 0;
            uint32_t mIdx = 0;
            uint32_t nIdx = 0;
            CalSmallBlockIdx(basicIdx, batchIdx, mIdx, nIdx);
            basicIdx += usedCoreNum_;
            CalSmallBlockCore(batchIdx, mIdx, nIdx);
        }
    }

    __aicore__ inline void CalSmallBlockIdx(
        uint64_t basicBlockIdx, uint32_t& batchIdx, uint32_t& mIdx, uint32_t& nIdx)
    {
        uint64_t mnCnt = mCnt_ * nCnt_;
        batchIdx = basicBlockIdx / mnCnt;
        basicBlockIdx -= static_cast<uint64_t>(batchIdx) * mnCnt;
        mIdx = basicBlockIdx / nCnt_;
        basicBlockIdx -= static_cast<uint64_t>(mIdx) * nCnt_;
        nIdx = basicBlockIdx;
    }

    __aicore__ inline void CalSmallBlockCore(uint32_t batchIdx, uint32_t mIdx, uint32_t nIdx)
    {
        uint32_t mStart = mIdx * singleCoreM_;
        uint32_t nStart = nIdx * singleCoreCin_;
        if (mStart >= hiWi_ || nStart >= cin_) {
            return;
        }
        bool fullM = mStart + singleCoreM_ <= hiWi_;
        bool fullN = nStart + singleCoreCin_ <= cin_;
        uint32_t curM = fullM ? singleCoreM_ : hiWi_ - mStart;
        uint32_t curN = fullN ? singleCoreCin_ : cin_ - nStart;

        LocalTensor<dedyType> a1(TPosition::A1, 0, a1ElemCount_);
        LocalTensor<filterType> b1(TPosition::B1, b1OffBytes_, b1ElemCount_);
        LocalTensor<L0cT> c0(TPosition::CO1, 0, (256 * 1024) / sizeof(L0cT));
        uint32_t curMAlign = fullM ? singleCoreMAlign_ : Convolution3DBackpropFunc::AlignUp16(curM);
        uint32_t curNAlign = fullN ? singleCoreCinAlign_ : Convolution3DBackpropFunc::AlignUp16(curN);
        uint32_t blockBaseN = fullN ? singleCoreBlockBaseN_ : DivCeil(curNAlign, 16);
        MmadParams biasMmadParams;
        biasMmadParams.m = curMAlign;
        biasMmadParams.n = curNAlign;
        MmadParams mmadParams;
        mmadParams.m = curMAlign;
        mmadParams.n = curNAlign;

        bool firstMmad = true;
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));

        LoadDedyL1(a1, batchIdx);
        LoadWeightL1(b1, nStart, curN, curNAlign);
        LoadBiasScaleL1(nStart, curN);
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2));
        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2));
        if (hasBias_) {
            LoadBiasToBT(curN);
        }
        if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (vectorQuant_) {
                SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(3));
                WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(3));
            }
        }
        SetupLoadDataRepeat(curMAlign);
        LoadData3DParamsV2<dedyType> al0Params;
        SetupLoadAL0Base(al0Params, mStart, curMAlign);
        LoadData2DParamsV2 bl0Params;
        SetupLoadBL0Base(bl0Params, blockBaseN);

        for (uint32_t kIter = 0, kOff = 0; kIter < kIter_; ++kIter, kOff += baseK_) {
            bool isLastK = kIter == lastKIter_;
            uint32_t curK = isLastK ? kTail_ : baseK_;
            uint32_t curKStep = isLastK ? kTailStep_ : baseKStep_;
            uint32_t buf = kIter & 1;
            event_t eventId = static_cast<event_t>(buf);
            LocalTensor<dedyType> a0(TPosition::A2, buf * CONV3D_DX_SMALL_AL0_BUF_BYTES,
                CONV3D_DX_SMALL_AL0_BUF_BYTES / sizeof(dedyType));
            LocalTensor<filterType> b0(TPosition::B2, buf * CONV3D_DX_SMALL_BL0_BUF_BYTES,
                CONV3D_DX_SMALL_BL0_BUF_BYTES / sizeof(filterType));
            WaitFlag<HardEvent::M_MTE1>(eventId);
            LoadAL0(a0, a1, al0Params, kOff, curK);
            LoadBL0(b0, b1, bl0Params, kOff, curKStep, blockBaseN);
            SetFlag<HardEvent::MTE1_M>(eventId);
            WaitFlag<HardEvent::MTE1_M>(eventId);
            if (firstMmad && hasBias_) {
                LocalTensor<L0cT> biasBT(TPosition::C2, 0, Convolution3DBackpropFunc::AlignUp16(curN));
                biasMmadParams.k = curK;
                biasMmadParams.cmatrixInitVal = false;
                biasMmadParams.cmatrixSource = true;
                biasMmadParams.isBias = true;
                Mmad(c0, a0, b0, biasBT, biasMmadParams);
                firstMmad = false;
                SetFlag<HardEvent::M_MTE1>(eventId);
                continue;
            }
            mmadParams.k = curK;
            mmadParams.cmatrixInitVal = firstMmad;
            mmadParams.cmatrixSource = false;
            Mmad(c0, a0, b0, mmadParams);
            firstMmad = false;
            SetFlag<HardEvent::M_MTE1>(eventId);
        }

        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        CopyOut(c0, batchIdx, mStart, nStart, curM, curMAlign, curN);
    }

    template <typename srcType>
    __aicore__ inline void InitL1ZeroValue(const LocalTensor<srcType>& tensor)
    {
        uint32_t len = tensor.GetSize() * sizeof(srcType);
        if constexpr (sizeof(srcType) == 1) {
            InitConstValue(tensor.template ReinterpretCast<uint16_t>(),
                {1, static_cast<uint16_t>(len / ONE_BLK_SIZE), 0, static_cast<uint16_t>(0)});
        } else {
            AscendC::InitConstValueParams<srcType> initParams;
            initParams.repeatTimes = 1;
            initParams.blockNum = len / ONE_BLK_SIZE;
            initParams.dstGap = 0;
            initParams.initValue = static_cast<srcType>(0);
            InitConstValue(tensor, initParams);
        }
        PipeBarrier<PIPE_MTE2>();
    }

    __aicore__ inline void InitL1ZeroDedy(const LocalTensor<dedyType>& tensor)
    {
        InitL1ZeroValue(tensor);
    }

    __aicore__ inline void InitL1ZeroFilter(const LocalTensor<filterType>& tensor)
    {
        InitL1ZeroValue(tensor);
    }

    __aicore__ inline void LoadDedyL1(const LocalTensor<dedyType>& a1, uint32_t batchIdx)
    {
        InitL1ZeroDedy(a1);
        Dn2NzParams params;
        params.dnNum = 1;
        params.nValue = static_cast<uint32_t>(hoWo_);
        params.dValue = cout_;
        params.srcDnMatrixStride = 0;
        params.srcDValue = static_cast<uint32_t>(doHoWo_);
        params.dstNzC0Stride = static_cast<uint32_t>(hoWo_);
        params.dstNzNStride = 1;
        params.dstNzMatrixStride = 0;
        uint64_t srcOffset = static_cast<uint64_t>(batchIdx) * cout_ * doHoWo_;
        DataCopy(a1, dedyGm_[srcOffset], params);
    }

    __aicore__ inline void LoadWeightL1(
        const LocalTensor<filterType>& b1, uint32_t nStart, uint32_t curN, uint32_t curNAlign)
    {
        InitL1ZeroFilter(b1);
        Dn2NzParams params;
        params.dnNum = static_cast<uint32_t>(hkWk_);
        params.dValue = cout_;
        params.nValue = curN;
        params.srcDnMatrixStride = cin_;
        params.srcDValue = cin_ * static_cast<uint32_t>(hkWk_);
        params.dstNzMatrixStride = curNAlign << c0BitsB_;
        params.dstNzC0Stride = static_cast<uint32_t>(hkWk_) * curNAlign;
        params.dstNzNStride = 1;
        uint64_t srcOffset = static_cast<uint64_t>(nStart);
        DataCopy(b1, filterGm_[srcOffset], params);
    }

    template <typename channelWiseType>
    __aicore__ inline void LoadChannelWiseL1(const LocalTensor<channelWiseType>& dst,
        const GlobalTensor<channelWiseType>& src, uint32_t loadNum)
    {
        InitL1ZeroValue(dst);
        DataCopyParams dataCopyParams(1, loadNum * sizeof(channelWiseType), 0, 0);
        uint8_t rightPadding = static_cast<uint8_t>(
            ((loadNum * sizeof(channelWiseType) + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE) /
                sizeof(channelWiseType) - loadNum);
        DataCopyPadParams padParams(true, 0, rightPadding, 0);
        DataCopyPad<channelWiseType>(dst, src, dataCopyParams, padParams);
    }

    __aicore__ inline void LoadBiasScaleL1(uint32_t nStart, uint32_t curN)
    {
        if (hasBias_) {
            LocalTensor<biasType> biasL1(TPosition::A1, biasL1OffBytes_, singleCoreCin_);
            LoadChannelWiseL1<biasType>(biasL1, biasGm_[nStart], curN);
        }
        if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (vectorQuant_) {
                LocalTensor<scaleType> scaleL1(TPosition::A1, scaleL1OffBytes_, singleCoreCin_);
                LoadChannelWiseL1<scaleType>(scaleL1, scaleGm_[nStart], curN);
            }
        }
    }

    __aicore__ inline void LoadBiasToBT(uint32_t curN)
    {
        LocalTensor<L0cT> biasBT(TPosition::C2, 0, Convolution3DBackpropFunc::AlignUp16(curN));
        LocalTensor<biasType> biasL1(TPosition::A1, biasL1OffBytes_, singleCoreCin_);
        uint32_t blockCnt = (curN * sizeof(biasType) + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE;
        DataCopyParams dataCopyParams(1, static_cast<uint16_t>(blockCnt), 0, 0);
        DataCopy(biasBT, biasL1, dataCopyParams);
    }

    __aicore__ inline void SetupLoadDataRepeat(uint32_t curMAlign)
    {
#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
        LoadDataRepeatParamWithStride repeatParam = {0, 1, 0, static_cast<uint16_t>(DivCeil(curMAlign, 16))};
        SetLoadDataRepeatWithStride(repeatParam);
#else
        LoadDataRepeatParam repeatParam = {0, 1, 0, static_cast<uint16_t>(DivCeil(curMAlign, 16))};
        SetLoadDataRepeat(repeatParam);
#endif
    }

    __aicore__ inline void SetupLoadAL0Base(LoadData3DParamsV2<dedyType>& params, uint32_t mStart, uint32_t curMAlign)
    {
        params.filterW = wk_;
        params.filterH = hk_;
        params.filterSizeW = filterSizeW_;
        params.filterSizeH = filterSizeH_;
        params.dilationFilterW = dilationW_;
        params.dilationFilterH = dilationH_;
        params.channelSize = coutAlign_;
        params.l1H = ho_;
        params.l1W = wo_;
        params.padList[0] = backpropPadLeft_;
        params.padList[1] = backpropPadRight_;
        params.padList[2] = backpropPadUp_;
        params.padList[3] = 255;
        params.strideW = 1;
        params.strideH = 1;
        params.mStartPt = mStart;
        params.mExtension = curMAlign;
        params.enTranspose = 0;
        params.fMatrixCtrl = 0;
    }

    __aicore__ inline void LoadAL0(LocalTensor<dedyType>& a0, const LocalTensor<dedyType>& a1,
        LoadData3DParamsV2<dedyType>& params, uint32_t kOff, uint32_t curK)
    {
        params.kStartPt = kOff;
        params.kExtension = curK;
#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
        LoadDataWithStride(a0, a1, params);
#else
        LoadData(a0, a1, params);
#endif
    }

    __aicore__ inline void SetupLoadBL0Base(LoadData2DParamsV2& params, uint32_t blockBaseN)
    {
        params.ifTranspose = 0;
        params.srcStride = -static_cast<int32_t>(blockBaseN);
        params.mStep = blockBaseN;
        params.dstStride = blockBaseN;
    }

    __aicore__ inline void LoadBL0(LocalTensor<filterType>& b0, const LocalTensor<filterType>& b1,
        LoadData2DParamsV2& params, uint32_t kOff, uint32_t curKStep, uint32_t blockBaseN)
    {
        uint32_t kStartPos = kOff >> c0BitsB_;
        uint32_t kEndPos = kStartPos + curKStep;
        uint32_t hwKStartIdx = kStartPos / hkWk32_;
        uint32_t hwKEndIdx = DivCeil(kEndPos, hkWk32_);
        uint32_t dstB2Offset = 0;
        for (uint32_t i = 0; i < hwKEndIdx - hwKStartIdx; ++i) {
            uint32_t curHWkStart = (hwKStartIdx + i) * hkWk32_;
            uint32_t curHWkEnd = curHWkStart + hkWk32_;
            uint32_t kStepStart = curHWkStart < kStartPos ? kStartPos : curHWkStart;
            uint32_t kStepEnd = curHWkEnd > kEndPos ? kEndPos : curHWkEnd;
            params.kStep = kStepEnd - kStepStart;
            params.kStartPosition = curHWkStart;
            params.mStartPosition = (curHWkEnd - 1 - kStepStart) * blockBaseN;
            LoadData(b0[dstB2Offset], b1, params);
            dstB2Offset += (kStepEnd - kStepStart) * blockBaseN * blockSizeB_;
        }
    }

    __aicore__ inline QuantMode_t GetSmallFixpipeQuantPre() const
    {
        switch (smallFixpipeQuantPre_) {
            case static_cast<uint8_t>(conv_bp_v2_kernel::SmallFixpipeQuantPre::F322BF16):
                return QuantMode_t::F322BF16;
            case static_cast<uint8_t>(conv_bp_v2_kernel::SmallFixpipeQuantPre::F322F16):
                return QuantMode_t::F322F16;
            case static_cast<uint8_t>(conv_bp_v2_kernel::SmallFixpipeQuantPre::VDEQF16):
                return QuantMode_t::VDEQF16;
            case static_cast<uint8_t>(conv_bp_v2_kernel::SmallFixpipeQuantPre::DEQF16):
                return QuantMode_t::DEQF16;
            case static_cast<uint8_t>(conv_bp_v2_kernel::SmallFixpipeQuantPre::VREQ8):
                return QuantMode_t::VREQ8;
            case static_cast<uint8_t>(conv_bp_v2_kernel::SmallFixpipeQuantPre::REQ8):
                return QuantMode_t::REQ8;
            default:
                return QuantMode_t::NoQuant;
        }
    }

    __aicore__ inline void SetFixpipeQuant(FixpipeParamsC310<CO2Layout::COLUMN_MAJOR>& params)
    {
        params.quantPre = GetSmallFixpipeQuantPre();
        if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (smallFixpipeUseScalarScale_) {
                params.deqScalar = scaleGm_.GetValue(0);
                return;
            }
        }
        if (smallFixpipeDeqScalar_ != 0) {
            params.deqScalar = smallFixpipeDeqScalar_;
        }
    }

    __aicore__ inline void CopyOut(const LocalTensor<L0cT>& c0, uint32_t batchIdx, uint32_t mStart,
        uint32_t nStart, uint32_t curM, uint32_t curMAlign, uint32_t curN)
    {
        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> params;
        params.params.dnNum = 1;
        params.params.srcNzMatrixStride = 0;
        params.params.dstDnMatrixStride = 0;
        params.params.srcNzC0Stride = 1;
        params.mSize = curM;
        params.nSize = curN;
        params.srcStride = curMAlign;
        params.dstStride = diHiWi_;
        SetFixpipeQuant(params);
        uint64_t batchOffset = static_cast<uint64_t>(batchIdx) * cin_ * diHiWi_;
        uint64_t dstOffset = batchOffset + static_cast<uint64_t>(nStart) * diHiWi_ + mStart;
        if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (vectorQuant_) {
                LocalTensor<scaleType> scaleL1(TPosition::A1, scaleL1OffBytes_, singleCoreCin_);
                Fixpipe<yType, L0cT, CFG_COLUMN_MAJOR>(yGm_[dstOffset], c0, scaleL1, params);
            } else {
                Fixpipe<yType, L0cT, CFG_COLUMN_MAJOR>(yGm_[dstOffset], c0, params);
            }
        } else {
            Fixpipe<yType, L0cT, CFG_COLUMN_MAJOR>(yGm_[dstOffset], c0, params);
        }
    }
};

} // namespace AscendC

#endif // CONV3D_BACKPROP_INPUT_SMALL_KERNEL_ADVANCE_H
