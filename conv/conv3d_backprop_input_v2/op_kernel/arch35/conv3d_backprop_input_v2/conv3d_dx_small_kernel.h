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
constexpr uint64_t CONV3D_DX_SMALL_DQ_SCALAR_QF_ONE = 0x37800000;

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
    uint64_t hoExpand_ = 0;
    uint64_t woExpand_ = 0;
    uint64_t hkWk_ = 0;
    uint64_t mCnt_ = 0;
    uint64_t nCnt_ = 0;
    uint64_t usedCoreNum_ = 0;
    uint64_t calRound_ = 0;
    uint64_t tailCnt_ = 0;
    uint32_t coutAlign_ = 0;
    uint32_t kTotal_ = 0;
    uint32_t kIter_ = 0;
    uint32_t a1ElemCount_ = 0;
    uint32_t b1OffBytes_ = 0;
    uint32_t b1ElemCount_ = 0;
    uint32_t biasL1OffBytes_ = 0;
    uint32_t scaleL1OffBytes_ = 0;
    uint32_t al0BufBytes_ = 0;
    uint32_t bl0BufBytes_ = 0;
    uint32_t l0Pbuffer_ = 1;
    uint32_t singleCoreM_ = 0;
    uint32_t singleCoreCin_ = 0;
    uint32_t cin_ = 0;
    uint32_t cout_ = 0;
    uint32_t ho_ = 0;
    uint32_t wo_ = 0;
    uint32_t wk_ = 0;
    uint32_t hk_ = 0;
    uint32_t dilationW_ = 0;
    uint32_t dilationH_ = 0;
    uint32_t strideW_ = 0;
    uint32_t strideH_ = 0;
    int32_t backpropPadLeft_ = 0;
    int32_t backpropPadRight_ = 0;
    int32_t backpropPadUp_ = 0;
    uint32_t c0_ = 0;
    uint8_t c0BitsA_ = 0;
    uint8_t c0BitsB_ = 0;
    uint32_t baseK_ = 0;
    uint8_t quantMode_ = 0;

    __aicore__ inline void InitSmallTiling(
        const conv_bp_v2_kernel::Conv3DBackpropInputV2TilingData *tilingData)
    {
        tiling_ = &tilingData->conv3DDxTiling;
        hiWi_ = tiling_->smallHiWi;
        diHiWi_ = tiling_->smallDiHiWi;
        hoWo_ = tiling_->smallHoWo;
        doHoWo_ = tiling_->smallDoHoWo;
        hoExpand_ = (static_cast<uint64_t>(tiling_->ho) - 1) * tiling_->strideH + 1;
        woExpand_ = (static_cast<uint64_t>(tiling_->wo) - 1) * tiling_->strideW + 1;
        hkWk_ = tiling_->smallHkWk;
        mCnt_ = tiling_->smallMCnt;
        nCnt_ = tiling_->smallNCnt;
        usedCoreNum_ = tiling_->smallUsedCoreNum;
        calRound_ = tiling_->smallCalRound;
        tailCnt_ = tiling_->smallTailCnt;
        coutAlign_ = tiling_->smallCoutAlign;
        kTotal_ = tiling_->smallKTotal;
        kIter_ = tiling_->smallKIter;
        a1ElemCount_ = tiling_->smallA1ElemCount;
        b1OffBytes_ = tiling_->smallB1OffBytes;
        b1ElemCount_ = tiling_->smallB1ElemCount;
        al0BufBytes_ = L0A_SIZE / tiling_->al0Pbuffer;
        bl0BufBytes_ = L0B_SIZE / tiling_->bl0Pbuffer;
        l0Pbuffer_ = tiling_->al0Pbuffer < tiling_->bl0Pbuffer ? tiling_->al0Pbuffer : tiling_->bl0Pbuffer;
        singleCoreM_ = static_cast<uint32_t>(tiling_->singleCoreM);
        singleCoreCin_ = tiling_->singleCoreCin;
        cin_ = tiling_->cin;
        cout_ = tiling_->cout;
        ho_ = tiling_->ho;
        wo_ = tiling_->wo;
        wk_ = tiling_->wk;
        hk_ = tiling_->hk;
        dilationW_ = tiling_->dilationW;
        dilationH_ = tiling_->dilationH;
        strideW_ = tiling_->strideW;
        strideH_ = tiling_->strideH;
        backpropPadLeft_ = tiling_->backpropPadLeft;
        backpropPadRight_ = tiling_->backpropPadRight;
        backpropPadUp_ = tiling_->backpropPadUp;
        c0_ = tiling_->c0;
        c0BitsA_ = tiling_->c0BitsA;
        c0BitsB_ = tiling_->c0BitsB;
        baseK_ = tiling_->baseK;
        quantMode_ = tiling_->quantMode;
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
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(4));
        for (uint64_t roundIdx = 0; roundIdx < curRound; ++roundIdx) {
            uint32_t batchIdx = 0;
            uint32_t mIdx = 0;
            uint32_t nIdx = 0;
            CalSmallBlockIdx(basicIdx, batchIdx, mIdx, nIdx);
            basicIdx += usedCoreNum_;
            CalSmallBlockCore(batchIdx, mIdx, nIdx);
        }
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(4));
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
        uint32_t curM = singleCoreM_;
        if (mStart + curM > hiWi_) {
            curM = hiWi_ - mStart;
        }
        uint32_t curN = singleCoreCin_;
        if (nStart + curN > cin_) {
            curN = cin_ - nStart;
        }

        LocalTensor<dedyType> a1(TPosition::A1, 0, a1ElemCount_);
        LocalTensor<filterType> b1(TPosition::B1, b1OffBytes_, b1ElemCount_);
        LocalTensor<L0cT> c0(TPosition::CO1, 0, (256 * 1024) / sizeof(L0cT));
        uint32_t curMAlign = Convolution3DBackpropFunc::AlignUp16(curM);
        uint32_t curNAlign = Convolution3DBackpropFunc::AlignUp16(curN);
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
            if (quantMode_ == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(3));
                WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(3));
            }
        }

        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(4));

        for (uint32_t kIter = 0; kIter < kIter_; ++kIter) {
            uint32_t kOff = kIter * baseK_;
            uint32_t curK = baseK_;
            if (kOff + curK > kTotal_) {
                curK = kTotal_ - kOff;
            }
            uint32_t buf = l0Pbuffer_ == 1 ? 0 : (kIter & 1);
            event_t eventId = static_cast<event_t>(buf);
            LocalTensor<dedyType> a0(TPosition::A2, buf * al0BufBytes_, al0BufBytes_ / sizeof(dedyType));
            LocalTensor<filterType> b0(TPosition::B2, buf * bl0BufBytes_, bl0BufBytes_ / sizeof(filterType));
            WaitFlag<HardEvent::M_MTE1>(eventId);
            LoadAL0(a0, a1, mStart, curMAlign, kOff, curK);
            LoadBL0(b0, b1, kOff, curK, curNAlign);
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

        SetFlag<HardEvent::M_FIX>(static_cast<event_t>(5));
        WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(5));

        CopyOut(c0, batchIdx, mStart, nStart, curM, curMAlign, curN);

        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(4));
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
        params.dnNum = ho_;
        params.nValue = wo_;
        params.dValue = cout_;
        params.srcDnMatrixStride = wo_;
        params.srcDValue = static_cast<uint32_t>(doHoWo_);
        params.dstNzC0Stride = static_cast<uint32_t>(hoExpand_ * woExpand_);
        params.dstNzNStride = strideW_;
        params.dstNzMatrixStride = static_cast<uint32_t>(strideH_ * woExpand_) << c0BitsA_;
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
            if (quantMode_ == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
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

    __aicore__ inline void LoadAL0(LocalTensor<dedyType>& a0, const LocalTensor<dedyType>& a1,
        uint32_t mStart, uint32_t curMAlign, uint32_t kOff, uint32_t curK)
    {
        LoadData3DParamsV2<dedyType> params;
        params.filterW = wk_;
        params.filterH = hk_;
        params.filterSizeW = (wk_ >> 8) & 255;
        params.filterSizeH = (hk_ >> 8) & 255;
        params.dilationFilterW = dilationW_;
        params.dilationFilterH = dilationH_;
        params.channelSize = coutAlign_;
        params.l1H = static_cast<uint32_t>(hoExpand_);
        params.l1W = static_cast<uint32_t>(woExpand_);
        params.padList[0] = static_cast<uint8_t>(backpropPadLeft_);
        params.padList[1] = static_cast<uint8_t>(backpropPadRight_);
        params.padList[2] = static_cast<uint8_t>(backpropPadUp_);
        params.padList[3] = 255;
        params.strideW = 1;
        params.strideH = 1;
        params.mStartPt = mStart;
        params.mExtension = curMAlign;
        params.kStartPt = kOff;
        params.kExtension = curK;
        params.enTranspose = 0;
        params.fMatrixCtrl = 0;
#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
        LoadDataRepeatParamWithStride repeatParam = {0, 1, 0, static_cast<uint16_t>(DivCeil(curMAlign, 16))};
        SetLoadDataRepeatWithStride(repeatParam);
        LoadDataWithStride(a0, a1, params);
#else
        LoadDataRepeatParam repeatParam = {0, 1, 0, static_cast<uint16_t>(DivCeil(curMAlign, 16))};
        SetLoadDataRepeat(repeatParam);
        LoadData(a0, a1, params);
#endif
    }

    __aicore__ inline void LoadBL0(LocalTensor<filterType>& b0, const LocalTensor<filterType>& b1,
        uint32_t kOff, uint32_t curK, uint32_t curNAlign)
    {
        uint32_t blockBaseN = DivCeil(curNAlign, 16);
        uint32_t blockSize = c0_ << 4;
        LoadData2DParamsV2 params;
        params.ifTranspose = 0;
        params.srcStride = -static_cast<int32_t>(blockBaseN);
        params.mStep = blockBaseN;
        params.dstStride = blockBaseN;
        uint32_t hkWk = static_cast<uint32_t>(hkWk_);
        uint32_t kStartPos = kOff >> c0BitsB_;
        uint32_t kEndPos = kStartPos + DivCeil(curK, c0_);
        uint32_t hwKStartIdx = kStartPos / hkWk;
        uint32_t hwKEndIdx = DivCeil(kEndPos, hkWk);
        uint32_t dstB2Offset = 0;
        for (uint32_t i = 0; i < hwKEndIdx - hwKStartIdx; ++i) {
            uint32_t curHWkStart = (hwKStartIdx + i) * hkWk;
            uint32_t curHWkEnd = curHWkStart + hkWk;
            uint32_t kStepStart = curHWkStart < kStartPos ? kStartPos : curHWkStart;
            uint32_t kStepEnd = curHWkEnd > kEndPos ? kEndPos : curHWkEnd;
            params.kStep = kStepEnd - kStepStart;
            params.kStartPosition = curHWkStart;
            params.mStartPosition = (curHWkEnd - 1 - kStepStart) * blockBaseN;
            LoadData(b0[dstB2Offset], b1, params);
            dstB2Offset += (kStepEnd - kStepStart) * blockBaseN * blockSize;
        }
    }

    __aicore__ inline void SetFixpipeQuant(FixpipeParamsC310<CO2Layout::COLUMN_MAJOR>& params)
    {
        if constexpr (std::is_same<yType, bfloat16_t>::value) {
            params.quantPre = QuantMode_t::F322BF16;
        } else if constexpr (std::is_same<yType, half>::value && std::is_same<L0cT, int32_t>::value) {
            if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
                if (quantMode_ == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                    params.quantPre = QuantMode_t::VDEQF16;
                } else {
                    params.quantPre = QuantMode_t::DEQF16;
                    params.deqScalar = scaleGm_.GetValue(0);
                }
            } else {
                params.quantPre = QuantMode_t::DEQF16;
                params.deqScalar = CONV3D_DX_SMALL_DQ_SCALAR_QF_ONE;
            }
        } else if constexpr (std::is_same<yType, half>::value) {
            params.quantPre = QuantMode_t::F322F16;
        } else if constexpr (std::is_same<yType, int8_t>::value) {
            if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
                if (quantMode_ == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                    params.quantPre = QuantMode_t::VREQ8;
                } else {
                    params.quantPre = QuantMode_t::REQ8;
                    params.deqScalar = scaleGm_.GetValue(0);
                }
            } else {
                params.quantPre = QuantMode_t::REQ8;
                params.deqScalar = CONV3D_DX_SMALL_DQ_SCALAR_QF_ONE;
            }
        } else {
            params.quantPre = QuantMode_t::NoQuant;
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
            if (quantMode_ == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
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
