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

constexpr uint8_t CONV3D_DX_SMALL_KERNEL_ENABLE = 2;
constexpr uint32_t CONV3D_DX_SMALL_L0C_ELEMS = (256 * 1024) / sizeof(float);
constexpr uint32_t CONV3D_DX_SMALL_AL0_BUF_BYTES = L0A_SIZE / 2;
constexpr uint32_t CONV3D_DX_SMALL_BL0_BUF_BYTES = L0B_SIZE / 2;

template <typename filterType, int filterFormat, typename dedyType, int dedyFormat, typename yType, int yFormat,
    typename biasType, int biasFormat, uint8_t b2Condition, uint8_t kernelSplitMode, uint8_t groupMode,
    uint8_t b1Condition = TPL_GM_TO_L1, bool enableC04Flag = false, typename scaleType = uint64_t,
    int scaleFormat = FORMAT_MAX>
class Conv3dDxSmallKernel : public Conv3dDxOswBlock<filterType, filterFormat, dedyType, dedyFormat, yType, yFormat,
    biasType, biasFormat, b2Condition, kernelSplitMode, groupMode, b1Condition, enableC04Flag, scaleType, scaleFormat> {
public:
    using Base = Conv3dDxOswBlock<filterType, filterFormat, dedyType, dedyFormat, yType, yFormat, biasType,
        biasFormat, b2Condition, kernelSplitMode, groupMode, b1Condition, enableC04Flag, scaleType, scaleFormat>;

    __aicore__ inline Conv3dDxSmallKernel() {}

    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR dedy, GM_ADDR y, GM_ADDR workSpace,
        const conv_bp_v2_kernel::Conv3DBackpropInputV2TilingData *tilingData, GM_ADDR bias = nullptr,
        GM_ADDR scale = nullptr)
    {
        if (tilingData->conv3DDxTiling.enableFullLoad == CONV3D_DX_SMALL_KERNEL_ENABLE) {
            InitSmallTiling(tilingData);
            smallKernelEnabled_ = IsSmallKernelSupported();
            if (smallKernelEnabled_) {
                filterGm_.SetGlobalBuffer((__gm__ filterType *)filter);
                dedyGm_.SetGlobalBuffer((__gm__ dedyType *)dedy);
                yGm_.SetGlobalBuffer((__gm__ yType *)y);
                return;
            }
            const_cast<conv_bp_v2_kernel::Conv3DBackpropInputV2TilingData *>(tilingData)
                ->conv3DDxTiling.enableFullLoad = static_cast<uint8_t>(0);
        }
        Base::Init(filter, dedy, y, workSpace, tilingData, bias, scale);
    }

    __aicore__ inline void Process()
    {
        if (!smallKernelEnabled_) {
            Base::Process();
            return;
        }

        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }

        if (GetAicBlockIdx() >= usedCoreNum_) {
            return;
        }

        CalSmallBlock();
    }

private:
    bool smallKernelEnabled_ = false;
    const conv_bp_v2_kernel::TConv3DInputV2Tiling* tiling_ = nullptr;
    GlobalTensor<filterType> filterGm_;
    GlobalTensor<dedyType> dedyGm_;
    GlobalTensor<yType> yGm_;

    uint64_t hiWi_ = 0;
    uint64_t diHiWi_ = 0;
    uint64_t hoWo_ = 0;
    uint64_t doHoWo_ = 0;
    uint64_t hkWk_ = 0;
    uint64_t mCnt_ = 0;
    uint64_t nCnt_ = 0;
    uint64_t totalCnt_ = 0;
    uint64_t usedCoreNum_ = 0;
    uint64_t calRound_ = 0;
    uint64_t tailCnt_ = 0;
    uint32_t coutAlign_ = 0;
    uint32_t cinAlign_ = 0;
    uint32_t kTotal_ = 0;
    uint32_t kIter_ = 0;
    uint32_t a1ElemCount_ = 0;
    uint32_t b1OffBytes_ = 0;
    uint32_t b1ElemCount_ = 0;

    __aicore__ inline bool IsSmallKernelSupported() const
    {
        if constexpr (GetFormat(filterFormat) != Convolution3DBackprop::CubeFormat::NDHWC ||
                      GetFormat(dedyFormat) != Convolution3DBackprop::CubeFormat::NCDHW ||
                      GetFormat(yFormat) != Convolution3DBackprop::CubeFormat::NCDHW) {
            return false;
        }
        return kernelSplitMode == TPL_NO_SPLIT_KERNEL &&
               b2Condition == TPL_REVERSE_ONLY &&
               b1Condition == TPL_GM_TO_L1 &&
               !enableC04Flag;
    }

    __aicore__ inline void InitSmallTiling(
        const conv_bp_v2_kernel::Conv3DBackpropInputV2TilingData *tilingData)
    {
        tiling_ = &tilingData->conv3DDxTiling;
        hiWi_ = static_cast<uint64_t>(tiling_->hi) * tiling_->wi;
        diHiWi_ = static_cast<uint64_t>(tiling_->di) * hiWi_;
        hoWo_ = static_cast<uint64_t>(tiling_->ho) * tiling_->wo;
        doHoWo_ = static_cast<uint64_t>(tiling_->dout) * hoWo_;
        hkWk_ = static_cast<uint64_t>(tiling_->hk) * tiling_->wk;
        coutAlign_ = Convolution3DBackpropFunc::AlignUp16(tiling_->cout);
        cinAlign_ = Convolution3DBackpropFunc::AlignUp16(tiling_->singleCoreCin);
        kTotal_ = coutAlign_ * tiling_->hk * tiling_->wk;
        kIter_ = DivCeil(kTotal_, tiling_->baseK);
        mCnt_ = DivCeil(hiWi_, tiling_->singleCoreM);
        nCnt_ = DivCeil(static_cast<uint64_t>(tiling_->cin), static_cast<uint64_t>(tiling_->singleCoreCin));
        totalCnt_ = static_cast<uint64_t>(tiling_->batch) * mCnt_ * nCnt_;
        usedCoreNum_ = totalCnt_ < GetBlockNum() ? totalCnt_ : GetBlockNum();
        calRound_ = usedCoreNum_ == 0 ? 0 : totalCnt_ / usedCoreNum_;
        tailCnt_ = usedCoreNum_ == 0 ? 0 : totalCnt_ - calRound_ * usedCoreNum_;
        a1ElemCount_ = tiling_->ho * tiling_->wo * coutAlign_;
        b1OffBytes_ = a1ElemCount_ * sizeof(dedyType);
        b1ElemCount_ = tiling_->hk * tiling_->wk * coutAlign_ * cinAlign_;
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
        uint32_t mStart = mIdx * tiling_->singleCoreM;
        uint32_t nStart = nIdx * tiling_->singleCoreCin;
        if (mStart >= hiWi_ || nStart >= tiling_->cin) {
            return;
        }
        uint32_t curM = tiling_->singleCoreM;
        if (mStart + curM > hiWi_) {
            curM = hiWi_ - mStart;
        }
        uint32_t curN = tiling_->singleCoreCin;
        if (nStart + curN > tiling_->cin) {
            curN = tiling_->cin - nStart;
        }

        LocalTensor<dedyType> a1(TPosition::A1, 0, a1ElemCount_);
        LocalTensor<filterType> b1(TPosition::B1, b1OffBytes_, b1ElemCount_);
        LocalTensor<float> c0(TPosition::CO1, 0, CONV3D_DX_SMALL_L0C_ELEMS);
        uint32_t curMAlign = Convolution3DBackpropFunc::AlignUp16(curM);
        uint32_t curNAlign = Convolution3DBackpropFunc::AlignUp16(curN);
        MmadParams mmadParams;
        mmadParams.m = curMAlign;
        mmadParams.n = curNAlign;

        bool firstMmad = true;
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));

        LoadDedyL1(a1, batchIdx);
        LoadWeightL1(b1, nStart, curN, curNAlign);
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2));
        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2));

        for (uint32_t kIter = 0; kIter < kIter_; ++kIter) {
            uint32_t kOff = kIter * tiling_->baseK;
            uint32_t curK = tiling_->baseK;
            if (kOff + curK > kTotal_) {
                curK = kTotal_ - kOff;
            }
            uint32_t buf = kIter & 1;
            event_t eventId = static_cast<event_t>(buf);
            LocalTensor<dedyType> a0(TPosition::A2, buf * CONV3D_DX_SMALL_AL0_BUF_BYTES,
                CONV3D_DX_SMALL_AL0_BUF_BYTES / sizeof(dedyType));
            LocalTensor<filterType> b0(TPosition::B2, buf * CONV3D_DX_SMALL_BL0_BUF_BYTES,
                CONV3D_DX_SMALL_BL0_BUF_BYTES / sizeof(filterType));
            WaitFlag<HardEvent::M_MTE1>(eventId);
            LoadAL0(a0, a1, mStart, curMAlign, kOff, curK);
            LoadBL0(b0, b1, kOff, curK, curNAlign);
            SetFlag<HardEvent::MTE1_M>(eventId);
            WaitFlag<HardEvent::MTE1_M>(eventId);
            mmadParams.k = curK;
            mmadParams.cmatrixInitVal = firstMmad;
            mmadParams.cmatrixSource = false;
            mmadParams.unitFlag = (kIter + 1 == kIter_) ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
            Mmad(c0, a0, b0, mmadParams);
            firstMmad = false;
            SetFlag<HardEvent::M_MTE1>(eventId);
        }

        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        CopyOut(c0, batchIdx, mStart, nStart, curM, curMAlign, curN);
    }

    __aicore__ inline void InitL1ZeroDedy(const LocalTensor<dedyType>& tensor)
    {
        AscendC::InitConstValueParams<dedyType> initParams;
        initParams.repeatTimes = 1;
        initParams.blockNum = a1ElemCount_ * sizeof(dedyType) / ONE_BLK_SIZE;
        initParams.dstGap = 0;
        initParams.initValue = static_cast<dedyType>(0);
        InitConstValue(tensor, initParams);
        PipeBarrier<PIPE_MTE2>();
    }

    __aicore__ inline void InitL1ZeroFilter(const LocalTensor<filterType>& tensor)
    {
        AscendC::InitConstValueParams<filterType> initParams;
        initParams.repeatTimes = 1;
        initParams.blockNum = b1ElemCount_ * sizeof(filterType) / ONE_BLK_SIZE;
        initParams.dstGap = 0;
        initParams.initValue = static_cast<filterType>(0);
        InitConstValue(tensor, initParams);
        PipeBarrier<PIPE_MTE2>();
    }

    __aicore__ inline void LoadDedyL1(const LocalTensor<dedyType>& a1, uint32_t batchIdx)
    {
        InitL1ZeroDedy(a1);
        Dn2NzParams params;
        params.dnNum = 1;
        params.nValue = static_cast<uint32_t>(hoWo_);
        params.dValue = tiling_->cout;
        params.srcDnMatrixStride = 0;
        params.srcDValue = static_cast<uint32_t>(doHoWo_);
        params.dstNzC0Stride = static_cast<uint32_t>(hoWo_);
        params.dstNzNStride = 1;
        params.dstNzMatrixStride = 0;
        uint64_t srcOffset = static_cast<uint64_t>(batchIdx) * tiling_->cout * doHoWo_;
        DataCopy(a1, dedyGm_[srcOffset], params);
    }

    __aicore__ inline void LoadWeightL1(
        const LocalTensor<filterType>& b1, uint32_t nStart, uint32_t curN, uint32_t curNAlign)
    {
        InitL1ZeroFilter(b1);
        Dn2NzParams params;
        params.dnNum = static_cast<uint32_t>(hkWk_);
        params.dValue = tiling_->cout;
        params.nValue = curN;
        params.srcDnMatrixStride = tiling_->cin;
        params.srcDValue = tiling_->cin * static_cast<uint32_t>(hkWk_);
        params.dstNzMatrixStride = curNAlign << tiling_->c0BitsB;
        params.dstNzC0Stride = static_cast<uint32_t>(hkWk_) * curNAlign;
        params.dstNzNStride = 1;
        uint64_t srcOffset = static_cast<uint64_t>(nStart);
        DataCopy(b1, filterGm_[srcOffset], params);
    }

    __aicore__ inline void LoadAL0(LocalTensor<dedyType>& a0, const LocalTensor<dedyType>& a1,
        uint32_t mStart, uint32_t curMAlign, uint32_t kOff, uint32_t curK)
    {
        LoadData3DParamsV2<dedyType> params;
        params.filterW = tiling_->wk;
        params.filterH = tiling_->hk;
        params.filterSizeW = (tiling_->wk >> 8) & 255;
        params.filterSizeH = (tiling_->hk >> 8) & 255;
        params.dilationFilterW = tiling_->dilationW;
        params.dilationFilterH = tiling_->dilationH;
        params.channelSize = coutAlign_;
        params.l1H = tiling_->ho;
        params.l1W = tiling_->wo;
        params.padList[0] = static_cast<uint8_t>(tiling_->backpropPadLeft);
        params.padList[1] = static_cast<uint8_t>(tiling_->backpropPadRight);
        params.padList[2] = static_cast<uint8_t>(tiling_->backpropPadUp);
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
        uint32_t blockSize = tiling_->c0 << 4;
        LoadData2DParamsV2 params;
        params.ifTranspose = 0;
        params.srcStride = -static_cast<int32_t>(blockBaseN);
        params.mStep = blockBaseN;
        params.dstStride = blockBaseN;
        uint32_t hkWk = static_cast<uint32_t>(hkWk_);
        uint32_t kStartPos = kOff >> tiling_->c0BitsB;
        uint32_t kEndPos = kStartPos + DivCeil(curK, tiling_->c0);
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
        } else if constexpr (std::is_same<yType, half>::value) {
            params.quantPre = QuantMode_t::F322F16;
        } else {
            params.quantPre = QuantMode_t::NoQuant;
        }
    }

    __aicore__ inline void CopyOut(const LocalTensor<float>& c0, uint32_t batchIdx, uint32_t mStart,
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
        uint64_t batchOffset = static_cast<uint64_t>(batchIdx) * tiling_->cin * diHiWi_;
        uint64_t dstOffset = batchOffset + static_cast<uint64_t>(nStart) * diHiWi_ + mStart;
        Fixpipe<yType, float, CFG_COLUMN_MAJOR>(yGm_[dstOffset], c0, params);
    }
};

} // namespace AscendC

#endif // CONV3D_BACKPROP_INPUT_SMALL_KERNEL_ADVANCE_H
