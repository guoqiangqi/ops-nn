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

namespace AscendC {

constexpr uint64_t CONV3D_DX_SMALL_DQ_SCALAR_QF_ONE = 0x37800000;
constexpr uint64_t CONV3D_DX_SMALL_DQ_SCALAR_ONE = 0x3F800000;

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
        hasScale_ = scale != nullptr;
        tiling_ = &tilingData->conv3DDxTiling;
        filterGm_.SetGlobalBuffer((__gm__ filterType *)filter);
        dedyGm_.SetGlobalBuffer((__gm__ dedyType *)dedy);
        yGm_.SetGlobalBuffer((__gm__ yType *)y);
        if (unlikely(hasBias_)) {
            biasGm_.SetGlobalBuffer((__gm__ biasType *)bias);
        }
        if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (!hasScale_) {
                return;
            }
            scaleGm_.SetGlobalBuffer((__gm__ scaleType *)scale);
        }
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIV_SHOULD_RETURN {
            return;
        }

        if (GetAicBlockIdx() >= tiling_->usedCoreNum) {
            return;
        }

        CalSmallBlock();
    }

private:
    struct SmallAPatchInfo {
        uint32_t mStartPt = 0;
        uint32_t curHoSize = 0;
        uint32_t woExpand = 1;
        uint32_t srcHoStart = 0;
        uint32_t srcWoStart = 0;
        uint32_t realWoSize = 1;
        uint32_t loadHoSize = 1;
        uint64_t dstOffset = 0;
        uint8_t padLeft = 0;
        uint8_t padRight = 0;
        uint8_t padUp = 0;
    };

    const conv_bp_v2_kernel::TConv3DInputV2Tiling* tiling_ = nullptr;
    GlobalTensor<filterType> filterGm_;
    GlobalTensor<dedyType> dedyGm_;
    GlobalTensor<yType> yGm_;
    GlobalTensor<biasType> biasGm_;
    GlobalTensor<scaleType> scaleGm_;

    bool hasBias_ = false;
    bool hasScale_ = false;

    __aicore__ inline uint32_t GetBiasL1OffBytes() const
    {
        uint32_t afterB1 = tiling_->b1OffBytes + tiling_->b1ElemCount * sizeof(filterType);
        return (afterB1 + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE;
    }

    __aicore__ inline uint32_t GetScaleL1OffBytes() const
    {
        uint32_t biasL1OffBytes = GetBiasL1OffBytes();
        uint32_t afterBias = hasBias_ ? biasL1OffBytes + tiling_->singleCoreCin * sizeof(biasType) : biasL1OffBytes;
        return (afterBias + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE;
    }

    __aicore__ inline void CalSmallBlock()
    {
        uint64_t blockIdx = GetAicBlockIdx();
        uint64_t curRound = tiling_->calRound + (blockIdx < tiling_->tailCnt ? 1 : 0);
        uint64_t basicIdx = blockIdx * tiling_->calRound + (blockIdx < tiling_->tailCnt ? blockIdx : tiling_->tailCnt);
        LocalTensor<dedyType> a1(TPosition::A1, 0, tiling_->a1ElemCount);
        LocalTensor<filterType> b1(TPosition::B1, tiling_->b1OffBytes, tiling_->b1ElemCount);
        LocalTensor<L0cT> c0(TPosition::CO1, 0, (256 * 1024) / sizeof(L0cT));
        bool isA1Loaded = false;
        bool isB1Loaded = false;
        bool isChannelWiseLoaded = false;
        uint32_t cachedBatchIdx = 0;
        uint32_t cachedMIdx = 0;
        uint32_t cachedB1NIdx = 0;
        uint32_t cachedChannelWiseNIdx = 0;
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(4));
        for (uint64_t roundIdx = 0; roundIdx < curRound; ++roundIdx) {
            uint32_t batchIdx = 0;
            uint32_t mIdx = 0;
            uint32_t nIdx = 0;
            CalSmallBlockIdx(basicIdx, batchIdx, mIdx, nIdx);
            ++basicIdx;
            bool loadA1 = !isA1Loaded || cachedBatchIdx != batchIdx || cachedMIdx != mIdx;
            bool loadB1 = !isB1Loaded || cachedB1NIdx != nIdx;
            bool loadChannelWise = !isChannelWiseLoaded || cachedChannelWiseNIdx != nIdx;
            CalSmallBlockCore(a1, b1, c0, batchIdx, mIdx, nIdx, loadA1, loadB1, loadChannelWise);
            if (loadA1) {
                cachedBatchIdx = batchIdx;
                cachedMIdx = mIdx;
                isA1Loaded = true;
            }
            if (loadB1) {
                cachedB1NIdx = nIdx;
                isB1Loaded = true;
            }
            if (loadChannelWise) {
                cachedChannelWiseNIdx = nIdx;
                isChannelWiseLoaded = true;
            }
        }
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(4));
    }

    __aicore__ inline void CalSmallBlockIdx(
        uint64_t basicBlockIdx, uint32_t& batchIdx, uint32_t& mIdx, uint32_t& nIdx)
    {
        uint64_t mnCnt = tiling_->mCnt * tiling_->nCnt;
        batchIdx = basicBlockIdx / mnCnt;
        basicBlockIdx -= static_cast<uint64_t>(batchIdx) * mnCnt;
        mIdx = basicBlockIdx / tiling_->nCnt;
        basicBlockIdx -= static_cast<uint64_t>(mIdx) * tiling_->nCnt;
        nIdx = basicBlockIdx;
    }

    __aicore__ inline void CalSmallBlockCore(const LocalTensor<dedyType>& a1, const LocalTensor<filterType>& b1,
        const LocalTensor<L0cT>& c0, uint32_t batchIdx, uint32_t mIdx, uint32_t nIdx, bool loadA1, bool loadB1,
        bool loadChannelWise)
    {
        uint32_t mStart = mIdx * tiling_->singleCoreM;
        uint32_t nStart = nIdx * tiling_->singleCoreCin;
        if (mStart >= tiling_->hiWi || nStart >= tiling_->cin) {
            return;
        }
        uint32_t curM = tiling_->singleCoreM;
        if (mStart + curM > tiling_->hiWi) {
            curM = tiling_->hiWi - mStart;
        }
        uint32_t curN = tiling_->singleCoreCin;
        if (nStart + curN > tiling_->cin) {
            curN = tiling_->cin - nStart;
        }

        uint32_t curNAlign = Convolution3DBackpropFunc::AlignUp16(curN);
        if (loadB1) {
            LoadWeightL1(b1, nStart, curN, curNAlign);
        }
        if (loadChannelWise) {
            LoadBiasScaleL1(nStart, curN);
        }
        if (loadB1 || loadChannelWise) {
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2));
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2));
        }
        if (hasBias_) {
            LoadBiasToBT(curN);
        }
        if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (loadChannelWise &&
                tiling_->quantMode == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(3));
                WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(3));
            }
        }

        ComputeSmallMBlock(a1, b1, c0, batchIdx, mStart, nStart, curM, curN, curNAlign, loadA1);
    }

    __aicore__ inline void ComputeSmallMBlock(const LocalTensor<dedyType>& a1, const LocalTensor<filterType>& b1,
        const LocalTensor<L0cT>& c0, uint32_t batchIdx, uint32_t mStart, uint32_t nStart, uint32_t curM,
        uint32_t curN, uint32_t curNAlign, bool loadA1)
    {
        uint32_t curMAlign = Convolution3DBackpropFunc::AlignUp16(curM);
        SmallAPatchInfo patchInfo;
        if (!CalcSmallAPatchInfo(mStart, curMAlign, patchInfo)) {
            return;
        }
        if (loadA1 && !LoadDedyL1Patch(a1, batchIdx, patchInfo)) {
            return;
        }

        MmadParams biasMmadParams = {};
        biasMmadParams.m = curMAlign;
        biasMmadParams.n = curNAlign;
        biasMmadParams.unitFlag = 0;
        biasMmadParams.kDirectionAlign = 0;
        MmadParams mmadParams = {};
        mmadParams.m = curMAlign;
        mmadParams.n = curNAlign;
        mmadParams.unitFlag = 0;
        mmadParams.kDirectionAlign = 0;

        bool firstMmad = true;
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2));
        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(2));
        WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(4));

        for (uint32_t kIter = 0; kIter < tiling_->kIter; ++kIter) {
            uint32_t kOff = kIter * tiling_->baseK;
            uint32_t curK = tiling_->baseK;
            if (kOff + curK > tiling_->kTotal) {
                curK = tiling_->kTotal - kOff;
            }
            uint32_t buf = tiling_->l0Pbuffer == 1 ? 0 : (kIter & 1);
            event_t eventId = static_cast<event_t>(buf);
            LocalTensor<dedyType> a0(TPosition::A2, buf * tiling_->al0BufBytes,
                tiling_->al0BufBytes / sizeof(dedyType));
            LocalTensor<filterType> b0(TPosition::B2, buf * tiling_->bl0BufBytes,
                tiling_->bl0BufBytes / sizeof(filterType));
            WaitFlag<HardEvent::M_MTE1>(eventId);
            LoadAL0(a0, a1, patchInfo, curMAlign, kOff, curK);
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
        uint32_t blockNum = len / ONE_BLK_SIZE;
        constexpr uint32_t maxInitBlockNum = 255;
        uint32_t blockOffset = 0;
        if constexpr (sizeof(srcType) == 1) {
            LocalTensor<uint16_t> tensorU16 = tensor.template ReinterpretCast<uint16_t>();
            while (blockOffset < blockNum) {
                uint32_t curBlockNum = blockNum - blockOffset > maxInitBlockNum ?
                    maxInitBlockNum : blockNum - blockOffset;
                InitConstValue(tensorU16[blockOffset * ONE_BLK_SIZE / sizeof(uint16_t)],
                    {1, static_cast<uint16_t>(curBlockNum), 0, static_cast<uint16_t>(0)});
                blockOffset += curBlockNum;
            }
        } else {
            while (blockOffset < blockNum) {
                uint32_t curBlockNum = blockNum - blockOffset > maxInitBlockNum ?
                    maxInitBlockNum : blockNum - blockOffset;
                AscendC::InitConstValueParams<srcType> initParams;
                initParams.repeatTimes = 1;
                initParams.blockNum = curBlockNum;
                initParams.dstGap = 0;
                initParams.initValue = static_cast<srcType>(0);
                InitConstValue(tensor[blockOffset * ONE_BLK_SIZE / sizeof(srcType)], initParams);
                blockOffset += curBlockNum;
            }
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

    __aicore__ inline uint8_t GetSmallLoadPadLeft(uint32_t& srcWoStart, uint32_t& realWoSize, uint32_t& woExpand) const
    {
        srcWoStart = 0;
        realWoSize = tiling_->wo;
        woExpand = static_cast<uint32_t>(tiling_->woExpand);
        if (tiling_->backpropPadLeft >= 0 && tiling_->backpropPadRight >= 0) {
            return static_cast<uint8_t>(tiling_->backpropPadLeft);
        }

        uint32_t woStart = tiling_->backpropPadLeft < 0 ?
            DivCeil(static_cast<uint32_t>(-tiling_->backpropPadLeft), tiling_->strideW) : 0;
        uint32_t woEnd = tiling_->backpropPadRight < 0 ?
            DivCeil(static_cast<uint32_t>(static_cast<int32_t>(woExpand) + tiling_->backpropPadRight),
                tiling_->strideW) : DivCeil(woExpand, tiling_->strideW);
        srcWoStart = woStart;
        realWoSize = woEnd > woStart ? woEnd - woStart : 1;
        woExpand = realWoSize > 1 ? (realWoSize - 1) * tiling_->strideW + 1 : 1;
        return tiling_->backpropPadLeft < 0 ?
            static_cast<uint8_t>(woStart * tiling_->strideW + tiling_->backpropPadLeft) :
            static_cast<uint8_t>(tiling_->backpropPadLeft);
    }

    __aicore__ inline uint8_t GetSmallLoadPadRight() const
    {
        if (tiling_->backpropPadRight >= 0) {
            return static_cast<uint8_t>(tiling_->backpropPadRight);
        }
        uint32_t woEnd = DivCeil(static_cast<uint32_t>(static_cast<int32_t>(tiling_->woExpand) +
            tiling_->backpropPadRight), tiling_->strideW);
        return static_cast<uint8_t>(static_cast<int32_t>(tiling_->woExpand) + tiling_->backpropPadRight -
            static_cast<int32_t>((woEnd - 1) * tiling_->strideW + 1));
    }

    __aicore__ inline bool CalcSmallAPatchInfo(uint32_t mStart, uint32_t curM, SmallAPatchInfo& patchInfo)
    {
        uint32_t curHiIdx = mStart / tiling_->wi;
        uint32_t curWiIdx = mStart - curHiIdx * tiling_->wi;
        uint32_t hiCal = DivCeil(curM + curWiIdx, tiling_->wi);
        int32_t curHoIdx = static_cast<int32_t>(curHiIdx) - tiling_->backpropPadUp;
        int32_t endHoIdx = curHoIdx + static_cast<int32_t>(
            hiCal + (tiling_->hk - 1) * tiling_->dilationH);
        if (curHoIdx >= static_cast<int32_t>(tiling_->hoExpand) || endHoIdx <= 0) {
            return false;
        }

        uint32_t realStartHo = curHoIdx < 0 ? 0 : static_cast<uint32_t>(curHoIdx);
        uint32_t realEndHo = endHoIdx > static_cast<int32_t>(tiling_->hoExpand) ?
            static_cast<uint32_t>(tiling_->hoExpand) : static_cast<uint32_t>(endHoIdx);
        uint32_t curHoSize = realEndHo - realStartHo;
        uint32_t hDstDataSkipLine = 0;
        if (tiling_->strideH > 1 && realStartHo % tiling_->strideH != 0) {
            hDstDataSkipLine = DivCeil(realStartHo, tiling_->strideH) * tiling_->strideH - realStartHo;
        }
        if (curHoSize <= hDstDataSkipLine) {
            return false;
        }

        uint32_t srcWoStart = 0;
        uint32_t realWoSize = tiling_->wo;
        uint32_t woExpand = static_cast<uint32_t>(tiling_->woExpand);
        patchInfo.padLeft = GetSmallLoadPadLeft(srcWoStart, realWoSize, woExpand);
        patchInfo.padRight = GetSmallLoadPadRight();
        patchInfo.padUp = curHoIdx < 0 ? static_cast<uint8_t>(-curHoIdx) : 0;
        patchInfo.mStartPt = curWiIdx;
        patchInfo.curHoSize = curHoSize;
        patchInfo.woExpand = woExpand;
        patchInfo.srcHoStart = (realStartHo + hDstDataSkipLine) / tiling_->strideH;
        patchInfo.srcWoStart = srcWoStart;
        patchInfo.realWoSize = realWoSize;
        patchInfo.loadHoSize = DivCeil(curHoSize - hDstDataSkipLine, tiling_->strideH);
        patchInfo.dstOffset = static_cast<uint64_t>(hDstDataSkipLine) * woExpand << tiling_->c0BitsA;
        return true;
    }

    __aicore__ inline bool LoadDedyL1Patch(
        const LocalTensor<dedyType>& a1, uint32_t batchIdx, const SmallAPatchInfo& patchInfo)
    {
        InitL1ZeroDedy(a1);
        Dn2NzParams params = {};
        params.dnNum = patchInfo.loadHoSize;
        params.nValue = patchInfo.realWoSize;
        params.dValue = tiling_->cout;
        params.srcDnMatrixStride = tiling_->wo;
        params.srcDValue = static_cast<uint32_t>(tiling_->doHoWo);
        params.dstNzC0Stride = patchInfo.curHoSize * patchInfo.woExpand;
        params.dstNzNStride = tiling_->strideW;
        params.dstNzMatrixStride = static_cast<uint32_t>(tiling_->strideH * patchInfo.woExpand) << tiling_->c0BitsA;
        uint64_t srcOffset = static_cast<uint64_t>(batchIdx) * tiling_->cout * tiling_->doHoWo +
                             static_cast<uint64_t>(patchInfo.srcHoStart) * tiling_->wo + patchInfo.srcWoStart;
        DataCopy(a1[patchInfo.dstOffset], dedyGm_[srcOffset], params);
        return true;
    }

    __aicore__ inline void LoadWeightL1(
        const LocalTensor<filterType>& b1, uint32_t nStart, uint32_t curN, uint32_t curNAlign)
    {
        InitL1ZeroFilter(b1);
        Dn2NzParams params = {};
        params.dnNum = static_cast<uint32_t>(tiling_->hkWk);
        params.dValue = tiling_->cout;
        params.nValue = curN;
        params.srcDnMatrixStride = tiling_->cin;
        params.srcDValue = tiling_->cin * static_cast<uint32_t>(tiling_->hkWk);
        params.dstNzMatrixStride = curNAlign << tiling_->c0BitsB;
        params.dstNzC0Stride = static_cast<uint32_t>(tiling_->hkWk) * curNAlign;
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
            LocalTensor<biasType> biasL1(TPosition::A1, GetBiasL1OffBytes(), tiling_->singleCoreCin);
            LoadChannelWiseL1<biasType>(biasL1, biasGm_[nStart], curN);
        }
        if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (hasScale_ &&
                tiling_->quantMode == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                LocalTensor<scaleType> scaleL1(TPosition::A1, GetScaleL1OffBytes(), tiling_->singleCoreCin);
                LoadChannelWiseL1<scaleType>(scaleL1, scaleGm_[nStart], curN);
            }
        }
    }

    __aicore__ inline void LoadBiasToBT(uint32_t curN)
    {
        LocalTensor<L0cT> biasBT(TPosition::C2, 0, Convolution3DBackpropFunc::AlignUp16(curN));
        LocalTensor<biasType> biasL1(TPosition::A1, GetBiasL1OffBytes(), tiling_->singleCoreCin);
        uint32_t blockCnt = DivCeil(curN * sizeof(biasType), 64) << 1;
        DataCopyParams dataCopyParams(1, static_cast<uint16_t>(blockCnt), 0, 0);
        DataCopy(biasBT, biasL1, dataCopyParams);
        SetFlag<HardEvent::MTE1_M>(static_cast<event_t>(6));
        WaitFlag<HardEvent::MTE1_M>(static_cast<event_t>(6));
    }

    __aicore__ inline void LoadAL0(LocalTensor<dedyType>& a0, const LocalTensor<dedyType>& a1,
        const SmallAPatchInfo& patchInfo, uint32_t curMAlign, uint32_t kOff, uint32_t curK)
    {
        LoadData3DParamsV2<dedyType> params = {};
        params.filterW = tiling_->wk;
        params.filterH = tiling_->hk;
        params.filterSizeW = (tiling_->wk >> 8) & 255;
        params.filterSizeH = (tiling_->hk >> 8) & 255;
        params.dilationFilterW = tiling_->dilationW;
        params.dilationFilterH = tiling_->dilationH;
        params.channelSize = tiling_->coutAlign;
        params.l1H = patchInfo.curHoSize;
        params.l1W = patchInfo.woExpand;
        params.padList[0] = patchInfo.padLeft;
        params.padList[1] = patchInfo.padRight;
        params.padList[2] = patchInfo.padUp;
        params.padList[3] = 255;
        params.strideW = 1;
        params.strideH = 1;
        params.mStartPt = patchInfo.mStartPt;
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
        LoadData2DParamsV2 params = {};
        params.ifTranspose = 0;
        params.srcStride = -static_cast<int32_t>(blockBaseN);
        params.mStep = blockBaseN;
        params.dstStride = blockBaseN;
        uint32_t hkWk = static_cast<uint32_t>(tiling_->hkWk);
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
        } else if constexpr (std::is_same<yType, half>::value && std::is_same<L0cT, int32_t>::value) {
            if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
                if (!hasScale_) {
                    params.quantPre = QuantMode_t::DEQF16;
                    params.deqScalar = CONV3D_DX_SMALL_DQ_SCALAR_ONE;
                    return;
                }
                if (tiling_->quantMode == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                    params.quantPre = QuantMode_t::VDEQF16;
                } else {
                    params.quantPre = QuantMode_t::DEQF16;
                    params.deqScalar = scaleGm_.GetValue(0);
                }
            } else {
                params.quantPre = QuantMode_t::DEQF16;
                params.deqScalar = CONV3D_DX_SMALL_DQ_SCALAR_ONE;
            }
        } else if constexpr (std::is_same<yType, half>::value) {
            params.quantPre = QuantMode_t::F322F16;
        } else if constexpr (std::is_same<yType, int8_t>::value) {
            if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
                if (!hasScale_) {
                    params.quantPre = QuantMode_t::REQ8;
                    params.deqScalar = CONV3D_DX_SMALL_DQ_SCALAR_QF_ONE;
                    return;
                }
                if (tiling_->quantMode == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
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
        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> params = {};
        params.params.dnNum = 1;
        params.params.srcNzMatrixStride = 0;
        params.params.dstDnMatrixStride = 0;
        params.params.srcNzC0Stride = 1;
        params.mSize = curM;
        params.nSize = curN;
        params.srcStride = curMAlign;
        params.dstStride = tiling_->diHiWi;
        SetFixpipeQuant(params);
        uint64_t batchOffset = static_cast<uint64_t>(batchIdx) * tiling_->cin * tiling_->diHiWi;
        uint64_t dstOffset = batchOffset + static_cast<uint64_t>(nStart) * tiling_->diHiWi + mStart;
        if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (hasScale_ &&
                tiling_->quantMode == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                LocalTensor<scaleType> scaleL1(TPosition::A1, GetScaleL1OffBytes(), tiling_->singleCoreCin);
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
