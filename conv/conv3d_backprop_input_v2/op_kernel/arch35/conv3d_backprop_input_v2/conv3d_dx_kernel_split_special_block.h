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
 * \file conv3d_dx_kernel_split_special_block.h
 * \brief Independent split-H kernel for D=1, group=1, NCDHW I/O, NDHWC filter, B1 full-load case.
 */
#ifndef CONV3D_BACKPROP_INPUT_KERNEL_SPLIT_SPECIAL_BLOCK_H
#define CONV3D_BACKPROP_INPUT_KERNEL_SPLIT_SPECIAL_BLOCK_H

#include "conv3d_backprop_input_v2.h"
#include "conv3d_bp_input.h"
#include "basic_api/kernel_basic_intf.h"
#include "kernel_type.h"
#include "../../conv3d_backprop_input_v2_arch35_tiling_key.h"

namespace AscendC {

constexpr uint64_t CONV3D_DX_KS_SPECIAL_DQ_SCALAR_QF_ONE = 0x37800000;

template <typename filterType, int filterFormat, typename dedyType, int dedyFormat, typename yType, int yFormat,
    typename biasType, int biasFormat,
    uint8_t b2Condition, uint8_t kernelSplitMode, uint8_t groupMode,
    uint8_t b1Condition = TPL_GM_TO_L1,
    bool enableC04Flag = false, typename scaleType = uint64_t, int scaleFormat = FORMAT_MAX>
class Conv3dDxKsSpecialBlock {
public:
    using L0cT = typename Convolution3DBackprop::GetDstType<dedyType>::Type;

    __aicore__ inline Conv3dDxKsSpecialBlock() {}

    __aicore__ inline void Init(GM_ADDR filter, GM_ADDR dedy, GM_ADDR y, GM_ADDR workSpace,
        const conv_bp_v2_kernel::Conv3DBackpropInputV2TilingData *tilingData, GM_ADDR bias = nullptr,
        GM_ADDR scale = nullptr)
    {
        (void)workSpace;
        (void)bias;
        (void)scale;
        tiling_ = &tilingData->conv3DDxTiling;
        filterGm_.SetGlobalBuffer((__gm__ filterType *)filter);
        dedyGm_.SetGlobalBuffer((__gm__ dedyType *)dedy);
        yGm_.SetGlobalBuffer((__gm__ yType *)y);
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }

        if (GetAicBlockIdx() >= tiling_->usedCoreNum) {
            return;
        }

        CalKernelSplitBlock();
    }

private:
    const conv_bp_v2_kernel::TConv3DInputV2Tiling* tiling_ = nullptr;
    GlobalTensor<filterType> filterGm_;
    GlobalTensor<dedyType> dedyGm_;
    GlobalTensor<yType> yGm_;

    struct A1LoadInfo {
        uint32_t hoSize = 0;
        uint32_t mStartPt = 0;
        uint8_t padUp = 0;
    };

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

    static __aicore__ inline int32_t CalcSubKernelBackPadUp(
        int32_t kernelSize, int32_t stride, int32_t backPad, int32_t idx)
    {
        int32_t subKernelSize = (kernelSize + stride - idx - 1) / stride;
        int32_t subKernelBackPadUpMax = subKernelSize - 1;
        int32_t missPointNum = 0;
        int32_t curIdx = kernelSize - idx - backPad - 1;
        if (curIdx > 0) {
            missPointNum = (curIdx - 1) / stride + 1;
        }
        return subKernelBackPadUpMax - missPointNum;
    }

    __aicore__ inline void CalKernelSplitBlock()
    {
        uint64_t blockIdx = GetAicBlockIdx();
        uint64_t curRound = tiling_->calRound;
        if (blockIdx < tiling_->tailCnt) {
            ++curRound;
        }

        uint64_t basicIdx = blockIdx;
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(4));
        for (uint64_t roundIdx = 0; roundIdx < curRound; ++roundIdx) {
            uint32_t splitIdx = 0;
            uint32_t batchIdx = 0;
            uint32_t mIdx = 0;
            uint32_t nIdx = 0;
            CalBasicBlockIdx(basicIdx, splitIdx, batchIdx, mIdx, nIdx);
            basicIdx += tiling_->usedCoreNum;
            CalKernelSplitBlockCore(splitIdx, batchIdx, mIdx, nIdx);
        }
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(4));
    }

    __aicore__ inline void CalBasicBlockIdx(
        uint64_t basicBlockIdx, uint32_t& splitIdx, uint32_t& batchIdx, uint32_t& mIdx, uint32_t& nIdx)
    {
        uint64_t mnCnt = tiling_->mCnt * tiling_->nCnt;
        uint64_t batchMNCnt = static_cast<uint64_t>(tiling_->batch) * mnCnt;
        splitIdx = basicBlockIdx / batchMNCnt;
        basicBlockIdx -= static_cast<uint64_t>(splitIdx) * batchMNCnt;
        batchIdx = basicBlockIdx / mnCnt;
        basicBlockIdx -= static_cast<uint64_t>(batchIdx) * mnCnt;

        if (tiling_->hk / tiling_->strideH > 1 || tiling_->mCnt > tiling_->nCnt) {
            mIdx = basicBlockIdx / tiling_->nCnt;
            basicBlockIdx -= static_cast<uint64_t>(mIdx) * tiling_->nCnt;
            nIdx = basicBlockIdx;
        } else {
            nIdx = basicBlockIdx / tiling_->mCnt;
            basicBlockIdx -= static_cast<uint64_t>(nIdx) * tiling_->mCnt;
            mIdx = basicBlockIdx;
        }
    }

    __aicore__ inline void CalKernelSplitBlockCore(
        uint32_t splitIdx, uint32_t batchIdx, uint32_t mIdx, uint32_t nIdx)
    {
        uint32_t splitBaseHk = DivCeil(tiling_->hk, tiling_->strideH);
        uint32_t splitTailHk = tiling_->hk / tiling_->strideH;
        uint32_t baseHkIter =
            splitTailHk == splitBaseHk ? tiling_->strideH : tiling_->hk - splitTailHk * tiling_->strideH;
        uint32_t kernelStartIdx = tiling_->padUp % tiling_->strideH;
        kernelStartIdx = kernelStartIdx == 0 ? 0 : tiling_->strideH - kernelStartIdx;
        uint32_t kernelIdx = splitIdx + kernelStartIdx;
        if (kernelIdx >= tiling_->strideH) {
            kernelIdx = kernelIdx - (kernelIdx / tiling_->strideH) * tiling_->strideH;
        }

        uint64_t splitM = DivCeil(static_cast<uint64_t>(tiling_->hi), tiling_->strideH) * tiling_->wi;
        uint32_t kSTailIdx = tiling_->hi - (tiling_->hi / tiling_->strideH) * tiling_->strideH;
        if (kSTailIdx != 0 && kernelIdx >= kSTailIdx) {
            splitM = (static_cast<uint64_t>(tiling_->hi) / tiling_->strideH) * tiling_->wi;
        }
        uint64_t mStart = static_cast<uint64_t>(mIdx) * tiling_->singleCoreM;
        uint64_t nStart = static_cast<uint64_t>(nIdx) * tiling_->singleCoreCin;
        if (mStart >= splitM || nStart >= tiling_->cin) {
            return;
        }

        uint32_t curM = tiling_->singleCoreM;
        if (mStart + curM > splitM) {
            curM = splitM - mStart;
        }
        uint32_t curN = tiling_->singleCoreCin;
        if (nStart + curN > tiling_->cin) {
            curN = tiling_->cin - nStart;
        }
        uint32_t curSplitHk = splitIdx < baseHkIter ? splitBaseHk : splitTailHk;
        uint32_t curMAlign = Convolution3DBackpropFunc::AlignUp16(curM);
        uint32_t curNAlign = Convolution3DBackpropFunc::AlignUp16(curN);
        uint32_t curKTotal = Convolution3DBackpropFunc::AlignUp16(tiling_->cout) * curSplitHk * tiling_->wk;
        int32_t curBackpropPadUp =
            CalcSubKernelBackPadUp(tiling_->hk, tiling_->strideH, tiling_->backpropPadUp, splitIdx);

        LocalTensor<dedyType> a1(TPosition::A1, 0, tiling_->a1ElemCount);
        LocalTensor<filterType> b1(TPosition::B1, tiling_->b1OffBytes, tiling_->b1ElemCount);
        LocalTensor<L0cT> c0(TPosition::CO1, 0, (256 * 1024) / sizeof(L0cT));

        A1LoadInfo a1Info;
        if (!LoadDedyL1(a1, batchIdx, static_cast<uint32_t>(mStart), curM, curSplitHk, curBackpropPadUp, a1Info)) {
            return;
        }
        LoadWeightL1(b1, splitIdx, curSplitHk, static_cast<uint32_t>(nStart), curN, curNAlign);
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2));
        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2));
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(4));

        bool firstMmad = true;
        for (uint32_t kIter = 0; kIter < tiling_->kIter; ++kIter) {
            uint32_t kOff = kIter * tiling_->baseK;
            if (kOff >= curKTotal) {
                break;
            }
            uint32_t curK = tiling_->baseK;
            if (kOff + curK > curKTotal) {
                curK = curKTotal - kOff;
            }
            uint32_t buf = tiling_->l0Pbuffer == 1 ? 0 : (kIter & 1);
            event_t eventId = static_cast<event_t>(buf);
            LocalTensor<dedyType> a0(TPosition::A2, buf * tiling_->al0BufBytes,
                tiling_->al0BufBytes / sizeof(dedyType));
            LocalTensor<filterType> b0(TPosition::B2, buf * tiling_->bl0BufBytes,
                tiling_->bl0BufBytes / sizeof(filterType));
            WaitFlag<HardEvent::M_MTE1>(eventId);
            LoadAL0(a0, a1, curMAlign, kOff, curK, curSplitHk, a1Info);
            LoadBL0(b0, b1, kOff, curK, curNAlign, curSplitHk);
            SetFlag<HardEvent::MTE1_M>(eventId);
            WaitFlag<HardEvent::MTE1_M>(eventId);
            MmadParams params;
            params.m = curMAlign;
            params.n = curNAlign;
            params.k = curK;
            params.cmatrixInitVal = firstMmad;
            params.cmatrixSource = false;
            Mmad(c0, a0, b0, params);
            firstMmad = false;
            SetFlag<HardEvent::M_MTE1>(eventId);
        }

        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::M_FIX>(static_cast<event_t>(5));
        WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(5));
        CopyOut(c0, batchIdx, kernelIdx, static_cast<uint32_t>(mStart), static_cast<uint32_t>(nStart),
            curM, curMAlign, curN);
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(4));
    }

    __aicore__ inline bool LoadDedyL1(const LocalTensor<dedyType>& a1, uint32_t batchIdx, uint32_t mStart,
        uint32_t curM, uint32_t curSplitHk, int32_t curBackpropPadUp, A1LoadInfo& a1Info)
    {
        uint32_t curHiIdx = mStart / tiling_->wi;
        uint32_t curWiIdx = mStart - curHiIdx * tiling_->wi;
        uint32_t hiCal = DivCeil(curM + curWiIdx, tiling_->wi);
        int32_t curHoIdx = static_cast<int32_t>(curHiIdx) - curBackpropPadUp;
        int32_t endHoIdx = curHoIdx + static_cast<int32_t>(hiCal + curSplitHk - 1);
        if (curHoIdx >= static_cast<int32_t>(tiling_->ho) || endHoIdx <= 0) {
            return false;
        }
        uint32_t realStartHo = curHoIdx < 0 ? 0 : static_cast<uint32_t>(curHoIdx);
        uint32_t realEndHo = endHoIdx > static_cast<int32_t>(tiling_->ho) ? tiling_->ho : static_cast<uint32_t>(endHoIdx);
        a1Info.hoSize = realEndHo - realStartHo;
        a1Info.mStartPt = curWiIdx;
        a1Info.padUp = curHoIdx < 0 ? static_cast<uint8_t>(-curHoIdx) : 0;

        InitL1ZeroValue(a1);
        Dn2NzParams params;
        params.dnNum = a1Info.hoSize;
        params.nValue = tiling_->wo;
        params.dValue = tiling_->cout;
        params.srcDnMatrixStride = tiling_->wo;
        params.srcDValue = static_cast<uint32_t>(tiling_->doHoWo);
        params.dstNzC0Stride = static_cast<uint32_t>(a1Info.hoSize * tiling_->woExpand);
        params.dstNzNStride = tiling_->strideW;
        params.dstNzMatrixStride = static_cast<uint32_t>(tiling_->woExpand) << tiling_->c0BitsA;
        uint64_t srcOffset = static_cast<uint64_t>(batchIdx) * tiling_->cout * tiling_->doHoWo +
            static_cast<uint64_t>(realStartHo) * tiling_->wo;
        DataCopy(a1, dedyGm_[srcOffset], params);
        return true;
    }

    __aicore__ inline void LoadWeightL1(const LocalTensor<filterType>& b1, uint32_t splitIdx, uint32_t curSplitHk,
        uint32_t nStart, uint32_t curN, uint32_t curNAlign)
    {
        InitL1ZeroValue(b1);
        Dn2NzParams params;
        params.dnNum = tiling_->wk;
        params.srcDnMatrixStride = tiling_->cin;
        params.dstNzMatrixStride = curNAlign << tiling_->c0BitsB;
        params.dValue = tiling_->cout;
        params.srcDValue = tiling_->cin * static_cast<uint32_t>(tiling_->hkWk);
        params.dstNzC0Stride = curSplitHk * tiling_->wk * curNAlign;
        params.nValue = curN;
        params.dstNzNStride = 1;

        uint64_t srcBaseOffset = static_cast<uint64_t>(splitIdx) * tiling_->wk * tiling_->cin + nStart;
        uint64_t srcGmOffset = 0;
        uint32_t dstB1Offset = 0;
        for (uint32_t i = 0; i < curSplitHk; ++i) {
            DataCopy(b1[dstB1Offset], filterGm_[srcBaseOffset + srcGmOffset], params);
            srcGmOffset += static_cast<uint64_t>(tiling_->wk) * tiling_->cin * tiling_->strideH;
            dstB1Offset += tiling_->wk * params.dstNzMatrixStride;
        }
    }

    __aicore__ inline void LoadAL0(LocalTensor<dedyType>& a0, const LocalTensor<dedyType>& a1,
        uint32_t curMAlign, uint32_t kOff, uint32_t curK, uint32_t curSplitHk, const A1LoadInfo& a1Info)
    {
        LoadData3DParamsV2<dedyType> params;
        params.filterW = tiling_->wk;
        params.filterH = curSplitHk;
        params.filterSizeW = (tiling_->wk >> 8) & 255;
        params.filterSizeH = (curSplitHk >> 8) & 255;
        params.dilationFilterW = tiling_->dilationW;
        params.dilationFilterH = 1;
        params.channelSize = tiling_->coutAlign;
        params.l1H = a1Info.hoSize;
        params.l1W = static_cast<uint32_t>(tiling_->woExpand);
        params.padList[0] = static_cast<uint8_t>(tiling_->backpropPadLeft);
        params.padList[1] = static_cast<uint8_t>(tiling_->backpropPadRight);
        params.padList[2] = a1Info.padUp;
        params.padList[3] = 255;
        params.strideW = 1;
        params.strideH = 1;
        params.mStartPt = a1Info.mStartPt;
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
        uint32_t kOff, uint32_t curK, uint32_t curNAlign, uint32_t curSplitHk)
    {
        uint32_t blockBaseN = DivCeil(curNAlign, 16);
        uint32_t blockSize = tiling_->c0 << 4;
        LoadData2DParamsV2 params;
        params.ifTranspose = 0;
        params.srcStride = -static_cast<int32_t>(blockBaseN);
        params.mStep = blockBaseN;
        params.dstStride = blockBaseN;
        uint32_t splitHkWk = curSplitHk * tiling_->wk;
        uint32_t kStartPos = kOff >> tiling_->c0BitsB;
        uint32_t kEndPos = kStartPos + DivCeil(curK, tiling_->c0);
        uint32_t hwKStartIdx = kStartPos / splitHkWk;
        uint32_t hwKEndIdx = DivCeil(kEndPos, splitHkWk);
        uint32_t dstB2Offset = 0;
        for (uint32_t i = 0; i < hwKEndIdx - hwKStartIdx; ++i) {
            uint32_t curHWkStart = (hwKStartIdx + i) * splitHkWk;
            uint32_t curHWkEnd = curHWkStart + splitHkWk;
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
            params.quantPre = QuantMode_t::DEQF16;
            params.deqScalar = CONV3D_DX_KS_SPECIAL_DQ_SCALAR_QF_ONE;
        } else if constexpr (std::is_same<yType, half>::value) {
            params.quantPre = QuantMode_t::F322F16;
        } else if constexpr (std::is_same<yType, int8_t>::value) {
            params.quantPre = QuantMode_t::REQ8;
            params.deqScalar = CONV3D_DX_KS_SPECIAL_DQ_SCALAR_QF_ONE;
        } else {
            params.quantPre = QuantMode_t::NoQuant;
        }
    }

    __aicore__ inline void CopyOut(const LocalTensor<L0cT>& c0, uint32_t batchIdx, uint32_t kernelIdx,
        uint32_t mStart, uint32_t nStart, uint32_t curM, uint32_t curMAlign, uint32_t curN)
    {
        uint32_t curWiPos = tiling_->wi - (mStart % tiling_->wi);
        uint32_t headWi = (curWiPos == tiling_->wi) ? 0 : curWiPos;
        if (headWi > curM) {
            headWi = curM;
        }
        uint32_t leftM = curM - headWi;
        uint32_t midHi = leftM / tiling_->wi;
        uint32_t tailWi = leftM - midHi * tiling_->wi;

        int64_t skipDstOffset = static_cast<int64_t>(tiling_->wi) * (tiling_->strideH - 1);
        uint64_t curSkipMSize = (mStart / tiling_->wi) * static_cast<uint64_t>(skipDstOffset);
        uint64_t dstOffset = static_cast<uint64_t>(batchIdx) * tiling_->cin * tiling_->diHiWi +
            static_cast<uint64_t>(nStart) * tiling_->diHiWi + static_cast<uint64_t>(kernelIdx) * tiling_->wi +
            mStart + curSkipMSize;
        uint64_t srcOffset = 0;
        uint32_t srcWi = curM < tiling_->wi ? curM : tiling_->wi;

        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> params;
        params.params.srcNzC0Stride = 1;
        params.nSize = curN;
        params.srcStride = curMAlign;
        params.dstStride = tiling_->diHiWi;
        SetFixpipeQuant(params);

        if (headWi != 0) {
            params.params.dnNum = 1;
            params.params.srcNzMatrixStride = 0;
            params.params.dstDnMatrixStride = 0;
            params.mSize = headWi;
            Fixpipe<yType, L0cT, CFG_COLUMN_MAJOR>(yGm_[dstOffset], c0[srcOffset], params);
            srcOffset += static_cast<uint64_t>(headWi) * BLOCK_CUBE;
            dstOffset += headWi + skipDstOffset;
        }

        if (midHi != 0) {
            params.params.dnNum = midHi;
            params.params.srcNzMatrixStride = srcWi;
            params.params.dstDnMatrixStride = skipDstOffset + tiling_->wi;
            params.mSize = srcWi;
            Fixpipe<yType, L0cT, CFG_COLUMN_MAJOR>(yGm_[dstOffset], c0[srcOffset], params);
            srcOffset += static_cast<uint64_t>(midHi) * srcWi * BLOCK_CUBE;
            dstOffset += static_cast<uint64_t>(midHi) * params.params.dstDnMatrixStride;
        }

        if (tailWi != 0) {
            params.params.dnNum = 1;
            params.params.srcNzMatrixStride = 0;
            params.params.dstDnMatrixStride = 0;
            params.mSize = tailWi;
            Fixpipe<yType, L0cT, CFG_COLUMN_MAJOR>(yGm_[dstOffset], c0[srcOffset], params);
        }
    }
};

} // namespace AscendC

#endif // CONV3D_BACKPROP_INPUT_KERNEL_SPLIT_SPECIAL_BLOCK_H
