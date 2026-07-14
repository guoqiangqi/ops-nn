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
#if (__NPU_ARCH__ == 5102) // mdc场景使用定点化计算，enableFixVal = true
constexpr FixpipeConfig CFG_COLUMN_MAJOR_FIXED_POINT = {CO2Layout::COLUMN_MAJOR, false, true};
#else
constexpr FixpipeConfig CFG_COLUMN_MAJOR_FIXED_POINT = CFG_COLUMN_MAJOR;
#endif

namespace AscendC {

constexpr uint64_t CONV3D_DX_SMALL_DQ_SCALAR_QF_ONE = 0x37800000;
constexpr uint8_t EVENT_ID_FIX_M = 4;
constexpr uint8_t EVENT_ID_MTE2_FIX = 3;
constexpr uint8_t EVENT_ID_M_FIX = 5;
constexpr uint8_t EVENT_ID_M_MTE1_0 = 0;
constexpr uint8_t EVENT_ID_M_MTE1_1 = 1;
constexpr event_t EVENT_ID_A1_PING = static_cast<event_t>(0);
constexpr event_t EVENT_ID_A1_PONG = static_cast<event_t>(1);
constexpr event_t EVENT_ID_B1_READY = static_cast<event_t>(2);
constexpr uint32_t SMALL_KERNEL_L0_AB_BUF_SIZE = 64 * 1024;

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
        b1Valid_ = false;
        loadedNIdx_ = 0;
        tiling_ = &tilingData->conv3DDxTiling;
        filterGm_.SetGlobalBuffer((__gm__ filterType *)filter);
        dedyGm_.SetGlobalBuffer((__gm__ dedyType *)dedy);
        yGm_.SetGlobalBuffer((__gm__ yType *)y);
        if (unlikely(hasBias_)) {
            biasGm_.SetGlobalBuffer((__gm__ biasType *)bias);
        }
        if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            scaleGm_.SetGlobalBuffer((__gm__ scaleType *)scale);
        }
        ComputeScalarTiling();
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
    bool b1Valid_ = false;
    uint32_t loadedNIdx_ = 0;
    uint64_t hiWi_ = 0;
    uint64_t diHiWi_ = 0;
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
    uint32_t a1BufBytes_ = 0;
    uint32_t a1Pbuffer_ = 1;
    uint32_t b1OffBytes_ = 0;
    uint32_t b1ElemCount_ = 0;
    uint32_t al0BufBytes_ = 0;
    uint32_t bl0BufBytes_ = 0;
    uint32_t l0Pbuffer_ = 1;

    __aicore__ inline void ComputeScalarTiling()
    {
        hiWi_ = static_cast<uint64_t>(tiling_->hi) * tiling_->wi;
        diHiWi_ = static_cast<uint64_t>(tiling_->di) * hiWi_;
        uint64_t hoWo = static_cast<uint64_t>(tiling_->ho) * tiling_->wo;
        doHoWo_ = static_cast<uint64_t>(tiling_->dout) * hoWo;
        hoExpand_ = (static_cast<uint64_t>(tiling_->ho) - 1) * tiling_->strideH + 1;
        woExpand_ = (static_cast<uint64_t>(tiling_->wo) - 1) * tiling_->strideW + 1;
        hkWk_ = static_cast<uint64_t>(tiling_->hk) * tiling_->wk;
        coutAlign_ = static_cast<uint32_t>(
            DivCeil(static_cast<uint64_t>(tiling_->cout), static_cast<uint64_t>(tiling_->c0)) * tiling_->c0);
        uint32_t smallCinAlign = Convolution3DBackpropFunc::AlignUp16(tiling_->singleCoreCin);

        kTotal_ = static_cast<uint32_t>(static_cast<uint64_t>(coutAlign_) * tiling_->hk * tiling_->wk);
        kIter_ = static_cast<uint32_t>(DivCeil(static_cast<uint64_t>(kTotal_), static_cast<uint64_t>(tiling_->baseK)));
        mCnt_ = DivCeil(hiWi_, tiling_->singleCoreM);
        nCnt_ = DivCeil(static_cast<uint64_t>(tiling_->cin), static_cast<uint64_t>(tiling_->singleCoreCin));
        uint64_t smallTotalCnt = static_cast<uint64_t>(tiling_->batch) * mCnt_ * nCnt_;
        usedCoreNum_ = min(smallTotalCnt, tiling_->coreNum);
        calRound_ = usedCoreNum_ == 0 ? 0 : smallTotalCnt / usedCoreNum_;
        tailCnt_ = usedCoreNum_ == 0 ? 0 : smallTotalCnt - calRound_ * usedCoreNum_;
        uint64_t localHoExpand = CalSmallKernelLocalHo(tiling_->baseM, tiling_->wi, tiling_->hk,
            tiling_->dilationH, hoExpand_);
        a1ElemCount_ = static_cast<uint32_t>(localHoExpand * woExpand_ * coutAlign_);
        a1Pbuffer_ = tiling_->al1Pbuffer == 0 ? 1 : tiling_->al1Pbuffer;
        a1BufBytes_ = a1ElemCount_ * sizeof(dedyType);
        b1OffBytes_ = a1Pbuffer_ * a1BufBytes_;
        b1ElemCount_ = static_cast<uint32_t>(hkWk_ * coutAlign_ * smallCinAlign);
        l0Pbuffer_ = min(tiling_->al0Pbuffer, tiling_->bl0Pbuffer);
        if (l0Pbuffer_ == 0) {
            l0Pbuffer_ = 1;
        }
        al0BufBytes_ = SMALL_KERNEL_L0_AB_BUF_SIZE / l0Pbuffer_;
        bl0BufBytes_ = SMALL_KERNEL_L0_AB_BUF_SIZE / l0Pbuffer_;
    }

    __aicore__ inline static uint64_t CalSmallKernelLocalHo(uint64_t maxM, uint64_t wi, uint64_t hk,
        uint64_t dilationH, uint64_t hoExpand)
    {
        uint64_t hiCount = DivCeil(maxM + wi - 1, wi);
        uint64_t receptiveHo = hiCount + (hk - 1) * dilationH;
        return min(receptiveHo, hoExpand);
    }

    __aicore__ inline uint32_t GetBiasL1OffBytes() const
    {
        uint32_t afterB1 = b1OffBytes_ + b1ElemCount_ * sizeof(filterType);
        return (afterB1 + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE;
    }

    __aicore__ inline uint32_t GetScaleL1OffBytes() const
    {
        uint32_t biasL1OffBytes = GetBiasL1OffBytes();
        uint32_t afterBias = hasBias_ ? biasL1OffBytes + tiling_->singleCoreCin * sizeof(biasType) : biasL1OffBytes;
        return (afterBias + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE;
    }

    __aicore__ inline bool EnsureB1L1(uint32_t nIdx)
    {
        if (b1Valid_ && loadedNIdx_ == nIdx) {
            return false;
        }
        uint32_t nStart = nIdx * tiling_->singleCoreCin;
        uint32_t curN = tiling_->singleCoreCin;
        if (nStart + curN > tiling_->cin) {
            curN = tiling_->cin - nStart;
        }
        uint32_t curNAlign = Convolution3DBackpropFunc::AlignUp16(curN);
        LocalTensor<filterType> b1(TPosition::B1, b1OffBytes_, b1ElemCount_);
        LoadWeightL1(b1, nStart, curN, curNAlign);
        LoadBiasScaleL1(nStart, curN);
        loadedNIdx_ = nIdx;
        b1Valid_ = true;
        return true;
    }

    __aicore__ inline void PreloadSmallBlockA1(uint32_t batchIdx, uint32_t mIdx, uint32_t a1Buf)
    {
        uint32_t mStart = mIdx * tiling_->singleCoreM;
        uint32_t curM = tiling_->singleCoreM;
        if (mStart + curM > hiWi_) {
            curM = hiWi_ - mStart;
        }
        uint32_t curMAlign = Convolution3DBackpropFunc::AlignUp16(curM);
        uint32_t localHoStart = 0;
        uint32_t localHoSize = 0;
        uint32_t localPadUp = 0;
        uint32_t localMStart = 0;
        CalcLocalA1Params(mStart, curMAlign, localHoStart, localHoSize, localPadUp, localMStart);
        LocalTensor<dedyType> a1(TPosition::A1, a1Buf * a1BufBytes_, a1ElemCount_);
        LoadDedyL1(a1, batchIdx, localHoStart, localHoSize);
    }

    __aicore__ inline event_t GetA1EventId(uint32_t a1Buf) const
    {
        return a1Buf == 0 ? EVENT_ID_A1_PING : EVENT_ID_A1_PONG;
    }

    __aicore__ inline void CalSmallBlock()
    {
        uint64_t blockIdx = GetAicBlockIdx();
        uint64_t curRound = calRound_;
        if (blockIdx < tailCnt_) {
            ++curRound;
        }

        uint64_t basicIdx = blockIdx;
        uint32_t batchIdx = 0;
        uint32_t mIdx = 0;
        uint32_t nIdx = 0;
        CalSmallBlockIdx(basicIdx, batchIdx, mIdx, nIdx);
        SetFlag<HardEvent::FIX_M>(EVENT_ID_FIX_M);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_PING);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_PONG);
        if (EnsureB1L1(nIdx)) {
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID_B1_READY);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID_B1_READY);
        }

        // A1 DB_OFF
        if (a1Pbuffer_ == 1) {
            for (uint64_t roundIdx = 0; roundIdx < curRound; ++roundIdx) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_PING);
                PreloadSmallBlockA1(batchIdx, mIdx, 0);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID_A1_PING);
                CalSmallBlockCore(batchIdx, mIdx, nIdx, 0);
                if (roundIdx + 1 < curRound) {
                    basicIdx += usedCoreNum_;
                    CalSmallBlockIdx(basicIdx, batchIdx, mIdx, nIdx);
                }
            }
            WaitFlag<HardEvent::FIX_M>(EVENT_ID_FIX_M);
            return;
        }

        // A1 DB_ON
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID_A1_PING);
        PreloadSmallBlockA1(batchIdx, mIdx, 0);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID_A1_PING);

        for (uint64_t roundIdx = 0; roundIdx < curRound; ++roundIdx) {
            uint32_t curA1Buf = static_cast<uint32_t>(roundIdx & 1U);
            uint32_t nextA1Buf = curA1Buf ^ 1U;
            event_t nextA1EventId = GetA1EventId(nextA1Buf);
            if (roundIdx + 1 < curRound) {
                basicIdx += usedCoreNum_;
                uint32_t nextBatchIdx = 0;
                uint32_t nextMIdx = 0;
                uint32_t nextNIdx = 0;
                CalSmallBlockIdx(basicIdx, nextBatchIdx, nextMIdx, nextNIdx);
                WaitFlag<HardEvent::MTE1_MTE2>(nextA1EventId);
                PreloadSmallBlockA1(nextBatchIdx, nextMIdx, nextA1Buf);
                SetFlag<HardEvent::MTE2_MTE1>(nextA1EventId);
            }
            CalSmallBlockCore(batchIdx, mIdx, nIdx, curA1Buf);
            if (roundIdx + 1 < curRound) {
                CalSmallBlockIdx(basicIdx, batchIdx, mIdx, nIdx);
            }
        }
        WaitFlag<HardEvent::FIX_M>(EVENT_ID_FIX_M);
    }

    __aicore__ inline void CalSmallBlockIdx(
        uint64_t basicBlockIdx, uint32_t& batchIdx, uint32_t& mIdx, uint32_t& nIdx)
    {
        uint64_t mnCnt = mCnt_ * nCnt_;
        batchIdx = static_cast<uint32_t>(basicBlockIdx / mnCnt);
        basicBlockIdx -= static_cast<uint64_t>(batchIdx) * mnCnt;
        nIdx = static_cast<uint32_t>(basicBlockIdx / mCnt_);
        mIdx = static_cast<uint32_t>(basicBlockIdx - static_cast<uint64_t>(nIdx) * mCnt_);
    }

    __aicore__ inline void CalSmallBlockCore(uint32_t batchIdx, uint32_t mIdx, uint32_t nIdx, uint32_t a1Buf)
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

        LocalTensor<dedyType> a1(TPosition::A1, a1Buf * a1BufBytes_, a1ElemCount_);
        LocalTensor<filterType> b1(TPosition::B1, b1OffBytes_, b1ElemCount_);
        LocalTensor<L0cT> c0(TPosition::CO1, 0, (256 * 1024) / sizeof(L0cT));
        uint32_t curMAlign = Convolution3DBackpropFunc::AlignUp16(curM);
        uint32_t curNAlign = Convolution3DBackpropFunc::AlignUp16(curN);
        MmadParams mmadParams;
        mmadParams.m = curMAlign;
        mmadParams.n = curNAlign;

        bool firstMmad = true;
        event_t a1EventId = GetA1EventId(a1Buf);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_1);
        uint32_t localHoStart = 0;
        uint32_t localHoSize = 0;
        uint32_t localPadUp = 0;
        uint32_t localMStart = 0;
        CalcLocalA1Params(mStart, curMAlign, localHoStart, localHoSize, localPadUp, localMStart);
        WaitFlag<HardEvent::MTE2_MTE1>(a1EventId);
        if (EnsureB1L1(nIdx)) {
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID_B1_READY);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID_B1_READY);
        }
        if (hasBias_) {
            LoadBiasToBT(curN);
        }
        if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (tiling_->quantMode == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                SetFlag<HardEvent::MTE2_FIX>(EVENT_ID_MTE2_FIX);
                WaitFlag<HardEvent::MTE2_FIX>(EVENT_ID_MTE2_FIX);
            }
        }

        WaitFlag<HardEvent::FIX_M>(EVENT_ID_FIX_M);

        for (uint32_t kIter = 0; kIter < kIter_; ++kIter) {
            uint32_t kOff = kIter * tiling_->baseK;
            uint32_t curK = tiling_->baseK;
            if (kOff + curK > kTotal_) {
                curK = kTotal_ - kOff;
            }
            uint32_t buf = l0Pbuffer_ == 1 ? 0 : (kIter & 1);
            event_t eventId = static_cast<event_t>(buf);
            LocalTensor<dedyType> a0(TPosition::A2, buf * al0BufBytes_,
                al0BufBytes_ / sizeof(dedyType));
            LocalTensor<filterType> b0(TPosition::B2, buf * bl0BufBytes_,
                bl0BufBytes_ / sizeof(filterType));
            WaitFlag<HardEvent::M_MTE1>(eventId);
            LoadAL0(a0, a1, localHoSize, localPadUp, localMStart, curMAlign, kOff, curK);
            LoadBL0(b0, b1, kOff, curK, curNAlign);
            SetFlag<HardEvent::MTE1_M>(eventId);
            WaitFlag<HardEvent::MTE1_M>(eventId);
            if (kIter + 1 == kIter_) {
                SetFlag<HardEvent::MTE1_MTE2>(a1EventId);
            }
            mmadParams.k = curK;
            if (firstMmad && hasBias_) {
                LocalTensor<L0cT> biasBT(TPosition::C2, 0, Convolution3DBackpropFunc::AlignUp16(curN));
                mmadParams.cmatrixInitVal = false;
                mmadParams.cmatrixSource = true;
                mmadParams.isBias = true;
                Mmad(c0, a0, b0, biasBT, mmadParams);
            } else {
                mmadParams.cmatrixInitVal = firstMmad;
                mmadParams.cmatrixSource = false;
                mmadParams.isBias = false;
                Mmad(c0, a0, b0, mmadParams);
            }
            firstMmad = false;
            SetFlag<HardEvent::M_MTE1>(eventId);
        }

        WaitFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID_M_MTE1_1);

        SetFlag<HardEvent::M_FIX>(EVENT_ID_M_FIX);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID_M_FIX);

        CopyOut(c0, batchIdx, mStart, nStart, curM, curMAlign, curN);

        SetFlag<HardEvent::FIX_M>(EVENT_ID_FIX_M);
    }

    template <typename srcType>
    __aicore__ inline void InitL1ZeroValue(const LocalTensor<srcType>& tensor, bool useOffsetX = false)
    {
        uint32_t len = tensor.GetSize() * sizeof(srcType);
        uint16_t padValue = 0;
        if constexpr(std::is_same<srcType, int8_t>::value) {
            if (useOffsetX) {
                uint8_t offsetX = static_cast<uint8_t>(tiling_->offsetX);
                padValue = (static_cast<uint16_t>(offsetX)) << 8 | (static_cast<uint16_t>(offsetX));
            }
        }
        if constexpr (std::is_same<srcType, hifloat8_t>::value ||
        std::is_same<srcType, fp8_e4m3fn_t>::value ||
        std::is_same<srcType, int8_t>::value) {
            InitConstValue(tensor.template ReinterpretCast<uint16_t>(),
                {1, static_cast<uint16_t>(len / ONE_BLK_SIZE), 0, padValue});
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
        InitL1ZeroValue(tensor, true);
    }

    __aicore__ inline void InitL1ZeroFilter(const LocalTensor<filterType>& tensor)
    {
        InitL1ZeroValue(tensor);
    }

    __aicore__ inline void CalcLocalA1Params(uint32_t mStart, uint32_t curM, uint32_t& localHoStart,
        uint32_t& localHoSize, uint32_t& localPadUp, uint32_t& localMStart) const
    {
        uint32_t hiStart = mStart / tiling_->wi;
        localMStart = mStart - hiStart * tiling_->wi;
        uint32_t hiCount = DivCeil(localMStart + curM, tiling_->wi);
        int64_t receptiveStart = static_cast<int64_t>(hiStart) - tiling_->backpropPadUp;
        int64_t receptiveEnd = receptiveStart + hiCount +
            static_cast<int64_t>(tiling_->hk - 1) * tiling_->dilationH;
        int64_t hoExpand = static_cast<int64_t>(hoExpand_);
        int64_t validStart = receptiveStart < 0 ? 0 : receptiveStart;
        validStart = validStart > hoExpand ? hoExpand : validStart;
        int64_t validEnd = receptiveEnd < 0 ? 0 : receptiveEnd;
        validEnd = validEnd > hoExpand ? hoExpand : validEnd;

        bool hasValidDedy = validEnd > validStart;
        localHoStart = hasValidDedy ? static_cast<uint32_t>(validStart) : static_cast<uint32_t>(hoExpand);
        localHoSize = hasValidDedy ? static_cast<uint32_t>(validEnd - validStart) : 1;
        localPadUp = receptiveStart < 0 ? static_cast<uint32_t>(-receptiveStart) : 0;
    }

    __aicore__ inline void LoadDedyL1(const LocalTensor<dedyType>& a1, uint32_t batchIdx,
        uint32_t localHoStart, uint32_t localHoSize)
    {
        InitL1ZeroDedy(a1);
        uint32_t srcHoStart = DivCeil(localHoStart, tiling_->strideH);
        uint32_t srcHoEnd = DivCeil(localHoStart + localHoSize, tiling_->strideH);
        srcHoStart = srcHoStart > tiling_->ho ? tiling_->ho : srcHoStart;
        srcHoEnd = srcHoEnd > tiling_->ho ? tiling_->ho : srcHoEnd;
        if (srcHoStart >= srcHoEnd) {
            return;
        }

        Dn2NzParams params;
        params.dnNum = srcHoEnd - srcHoStart;
        params.nValue = tiling_->wo;
        params.dValue = tiling_->cout;
        params.srcDnMatrixStride = tiling_->wo;
        params.srcDValue = static_cast<uint32_t>(doHoWo_);
        params.dstNzC0Stride = localHoSize * static_cast<uint32_t>(woExpand_);
        params.dstNzNStride = tiling_->strideW;
        params.dstNzMatrixStride = static_cast<uint32_t>(tiling_->strideH * woExpand_) << tiling_->c0BitsA;
        uint64_t srcOffset = static_cast<uint64_t>(batchIdx) * tiling_->cout * doHoWo_ +
            static_cast<uint64_t>(srcHoStart) * tiling_->wo;
        // Preserve the expanded-dedy stride phase after rebasing the current M block to local A1.
        uint32_t dstHoStart = srcHoStart * tiling_->strideH - localHoStart;
        uint64_t dstOffset = (static_cast<uint64_t>(dstHoStart) * woExpand_) << tiling_->c0BitsA;
        DataCopy(a1[dstOffset], dedyGm_[srcOffset], params);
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
            if (tiling_->quantMode == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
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
    }

    __aicore__ inline void LoadAL0(LocalTensor<dedyType>& a0, const LocalTensor<dedyType>& a1,
        uint32_t localHoSize, uint32_t localPadUp, uint32_t localMStart, uint32_t curMAlign,
        uint32_t kOff, uint32_t curK)
    {
        LoadData3DParamsV2<dedyType> params;
        params.filterW = tiling_->wk;
        params.filterH = tiling_->hk;
        params.filterSizeW = (tiling_->wk >> 8) & 255;
        params.filterSizeH = (tiling_->hk >> 8) & 255;
        params.dilationFilterW = tiling_->dilationW;
        params.dilationFilterH = tiling_->dilationH;
        params.channelSize = coutAlign_;
        params.l1H = localHoSize;
        params.l1W = static_cast<uint32_t>(woExpand_);
        params.padList[0] = static_cast<uint8_t>(tiling_->backpropPadLeft);
        params.padList[1] = static_cast<uint8_t>(tiling_->backpropPadRight);
        params.padList[2] = static_cast<uint8_t>(localPadUp);
        params.padList[3] = 255;
        params.strideW = 1;
        params.strideH = 1;
        params.mStartPt = localMStart;
        params.mExtension = curMAlign;
        params.kStartPt = kOff;
        params.kExtension = curK;
        params.enTranspose = 0;
        params.fMatrixCtrl = 0;
        // 非对称量化计算场景需要在load3d时传入offsetX
        if constexpr (std::is_same<L0cT, int32_t>::value) {
            params.padValue = tiling_->offsetX;
        }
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
        } else if constexpr (std::is_same<yType, half>::value && std::is_same<L0cT, int32_t>::value) {
            if constexpr (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
                if (tiling_->quantMode == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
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
        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> params;
        params.params.dnNum = 1;
        params.params.srcNzMatrixStride = 0;
        params.params.dstDnMatrixStride = 0;
        params.params.srcNzC0Stride = 1;
        params.mSize = curM;
        params.nSize = curN;
        params.srcStride = curMAlign;
        params.dstStride = diHiWi_;
#if (__NPU_ARCH__ == 5102)
        params.preReluMode = static_cast<ReluMode>(tiling_->enRelu);
#endif
        SetFixpipeQuant(params);
        uint64_t batchOffset = static_cast<uint64_t>(batchIdx) * tiling_->cin * diHiWi_;
        uint64_t dstOffset = batchOffset + static_cast<uint64_t>(nStart) * diHiWi_ + mStart;
        if (GetScaleFormat(scaleFormat) != Convolution3DBackprop::CubeFormat::UNSUPPORT
            && tiling_->quantMode == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
            LocalTensor<scaleType> scaleL1(TPosition::A1, GetScaleL1OffBytes(), tiling_->singleCoreCin);
            if constexpr (std::is_same<filterType, half>::value) {
                Fixpipe<yType, L0cT, CFG_COLUMN_MAJOR_FIXED_POINT>(yGm_[dstOffset], c0, scaleL1, params);
            } else {
                Fixpipe<yType, L0cT, CFG_COLUMN_MAJOR>(yGm_[dstOffset], c0, scaleL1, params);
            }
        } else {
            if constexpr (std::is_same<filterType, half>::value) {
                Fixpipe<yType, L0cT, CFG_COLUMN_MAJOR_FIXED_POINT>(yGm_[dstOffset], c0, params);
            } else {
                Fixpipe<yType, L0cT, CFG_COLUMN_MAJOR>(yGm_[dstOffset], c0, params);
            }
        }
    }
};

} // namespace AscendC

#endif // CONV3D_BACKPROP_INPUT_SMALL_KERNEL_ADVANCE_H
