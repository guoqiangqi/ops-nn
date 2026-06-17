/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Scalar-optimized Conv2d kernel for tilingKey=501 scenarios (ONLY_MN_FULLLOAD).
 *
 * Key optimizations vs default Conv2dBase:
 *   1. uint16_t/uint32_t loop variables (reduced register pressure vs uint64_t)
 *   2. uint8_t ping-pong via bitwise AND (kl0 & 1) instead of modulo (kl0 % 2)
 *   3. Incremental pos tracking (posK += kL0) instead of modulo-based
 *   4. Local variable caching to avoid multi-level pointer dereferences
 */
#ifndef CONV2D_SCALAR_OPT_KERNEL_H
#define CONV2D_SCALAR_OPT_KERNEL_H

#include "kernel_operator.h"
#include "conv2d_v2_util.h"

using namespace AscendC;
using namespace conv;

constexpr uint32_t GN0 = 16;
constexpr uint32_t GM0 = 16;
constexpr uint32_t AL0_BUF_BYTES = L0A_SIZE / 2;
constexpr uint32_t BL0_BUF_BYTES = L0B_SIZE / 2;
constexpr uint32_t AL0_BUF_ELEMS = AL0_BUF_BYTES / sizeof(int8_t);
constexpr uint32_t BL0_BUF_ELEMS = BL0_BUF_BYTES / sizeof(int8_t);

static constexpr event_t EVT_MTE2_DONE = static_cast<event_t>(2);

template <typename fmapType, typename weightType, typename biasType, typename out0Type, typename out1Type = half>
class Conv2dScalarOptKernel {
public:
    using FmapT = fmapType;
    using WeightT = weightType;
    using BiasT = biasType;
    using Output0T = out0Type;
    using Output1T = out1Type;
    const static uint32_t GK0 = C0_SIZE / sizeof(WeightT);

    __aicore__ inline void Init(const Conv2DTilingData& tiling);
    __aicore__ inline void Process(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR y,
                                   const ExtendParams* extendParams);

private:
    static constexpr uint32_t L0C_ELEMS = (256 * 1024) / sizeof(int32_t);
    __aicore__ inline void LoadFmapL1(GM_ADDR x);
    __aicore__ inline void LoadWeightL1(GM_ADDR weight);
    __aicore__ inline void LoadBiasScaleL1(GM_ADDR bias, const ExtendParams* extendParams);
    __aicore__ inline void LoadBiasToBT();
    __aicore__ inline void SetupLoad3DBase();
    __aicore__ inline void DoLoadAL0(LocalTensor<FmapT>& al1, LocalTensor<FmapT>& al0,
                                      uint32_t kOff, uint16_t curK);
    __aicore__ inline void DoLoadBL0(LocalTensor<WeightT>& bl0, LocalTensor<WeightT>& bl1,
                                      uint32_t kOff, uint16_t curK);
    __aicore__ inline void DoCopyOut(GM_ADDR y, LocalTensor<int32_t>& cl0,
                                      uint32_t mOff, uint32_t curM, uint32_t curMAlign, uint32_t actualCo);

    const Conv2DTilingData* tiling_;
    bool coreActive_;

    uint32_t batchIdx_, nIdx_, mIdx_, mIdxStart_, actualM_, ml0_, totalM_;
    uint32_t actualCo_, n1PerCore_, n1Total_, k1Total_, kTotal_;
    uint32_t cinAligned_, orgWin_;
    uint32_t al1ElemCount_, bl1OffBytes_, bl1ElemCount_;
    uint32_t biasL1OffBytes_, scaleL1OffBytes_;
    uint32_t curHiLoadL1_, padTopL1_, padBottomL1_, hiLoadStart_;
    uint64_t load3dXtBase_, load3dXmTmp_;

    GlobalTensor<FmapT>   fmapGm_;
    GlobalTensor<WeightT> weightGm_;
    GlobalTensor<BiasT>   biasGm_;
    GlobalTensor<uint64_t> scaleGm_;
    GlobalTensor<Output0T> outputGm_;
};

// ---- Init ---- (aligned with Conv2dSmallKernel's Init pattern)
template <typename FmT, typename WtT, typename BiasT, typename OutT, typename Out1T>
__aicore__ inline void Conv2dScalarOptKernel<FmT, WtT, BiasT, OutT, Out1T>::Init(
    const Conv2DTilingData& tiling)
{
    tiling_ = &tiling;

    uint32_t blockIdx = GetBlockIdx();
    uint32_t totalBlocks = tiling_->batchDim * tiling_->nDim * tiling_->hoDim;
    if (blockIdx >= totalBlocks) { coreActive_ = false; return; }
    coreActive_ = true;

    uint32_t nxm = tiling_->nDim * tiling_->hoDim;
    uint32_t rem = blockIdx % nxm;
    nIdx_ = rem / tiling_->hoDim;
    mIdx_ = rem % tiling_->hoDim;
    batchIdx_ = blockIdx / nxm;

    cinAligned_ = AlignB(tiling_->singleCoreCi, GK0);
    orgWin_ = static_cast<uint32_t>(tiling_->win);
    outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(nullptr), 0);

    uint32_t coutStart = nIdx_ * tiling_->singleCoreCo;
    if (coutStart >= tiling_->cout) {
        coreActive_ = false; return;
    } else if (coutStart + tiling_->singleCoreCo > tiling_->cout) {
        actualCo_ = tiling_->cout - coutStart;
    } else {
        actualCo_ = tiling_->singleCoreCo;
    }

    totalM_ = static_cast<uint32_t>(tiling_->hout * tiling_->wout);
    uint32_t singleCoreM = static_cast<uint32_t>(tiling_->singleCoreHo);
    mIdxStart_ = mIdx_ * singleCoreM;
    actualM_ = singleCoreM;
    if (mIdxStart_ + actualM_ > totalM_) actualM_ = totalM_ - mIdxStart_;
    ml0_ = AlignB(actualM_, GM0);

    kTotal_ = cinAligned_ * tiling_->kh * tiling_->kw;
    n1PerCore_ = tiling_->singleCoreCo / GN0;
    n1Total_ = AlignB(tiling_->cout, GN0) / GN0;
    k1Total_ = AlignB(kTotal_, GK0) / GK0;

    uint32_t orgWo = static_cast<uint32_t>(tiling_->wout);
    uint32_t hoStart = mIdxStart_ / orgWo;
    uint32_t hoEnd = (mIdxStart_ + actualM_ - 1) / orgWo;
    uint32_t hiStart = hoStart * tiling_->strideH;
    uint32_t hiEnd = hoEnd * tiling_->strideH + tiling_->dilationH * (tiling_->kh - 1);
    uint32_t hiTotal = hiEnd - hiStart + 1;

    padTopL1_ = 0; padBottomL1_ = 0;
    curHiLoadL1_ = hiTotal;
    hiLoadStart_ = hiStart;
    if (hiStart < tiling_->padTop) {
        padTopL1_ = tiling_->padTop - hiStart;
        curHiLoadL1_ -= padTopL1_;
        hiLoadStart_ = 0;
    } else {
        hiLoadStart_ = hiStart - tiling_->padTop;
    }
    uint32_t hinVal = static_cast<uint32_t>(tiling_->hin);
    if (hiEnd >= hinVal + tiling_->padTop) {
        padBottomL1_ = hiEnd - (hinVal + tiling_->padTop) + 1;
        curHiLoadL1_ -= padBottomL1_;
    }

    al1ElemCount_ = curHiLoadL1_ * orgWin_ * cinAligned_;
    bl1OffBytes_ = al1ElemCount_ * sizeof(FmT);
    bl1ElemCount_ = k1Total_ * n1PerCore_ * GN0 * GK0;
    biasL1OffBytes_ = AlignB(bl1OffBytes_ + bl1ElemCount_ * sizeof(WtT), 32);
    uint32_t afterBias = tiling_->hasBias ?
        biasL1OffBytes_ + tiling_->singleCoreCo * sizeof(BiasT) : biasL1OffBytes_;
    scaleL1OffBytes_ = AlignB(afterBias, 32);
}

// ---- Process: scalar-optimized K loop ----
template <typename FmT, typename WtT, typename BiasT, typename OutT, typename Out1T>
__aicore__ inline void Conv2dScalarOptKernel<FmT, WtT, BiasT, OutT, Out1T>::Process(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR y,
    const ExtendParams* extendParams)
{
    if (!coreActive_) return;

    fmapGm_.SetGlobalBuffer(reinterpret_cast<__gm__ FmT*>(x),
                            tiling_->cin * tiling_->hin * tiling_->win);
    weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ WtT*>(weight),
                              k1Total_ * n1Total_ * GN0 * GK0);
    biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ BiasT*>(bias) + nIdx_ * tiling_->singleCoreCo,
                            tiling_->singleCoreCo);
    uint64_t hwOut = static_cast<uint64_t>(tiling_->hout) * tiling_->wout;
    uint64_t batchOutOff = static_cast<uint64_t>(batchIdx_) * tiling_->cout * hwOut;
    uint64_t nOutOff = static_cast<uint64_t>(nIdx_) * tiling_->singleCoreCo * hwOut;
    outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(y) + batchOutOff + nOutOff,
                              tiling_->singleCoreCo * hwOut);

    LoadFmapL1(x);
    LoadWeightL1(weight);
    LoadBiasScaleL1(bias, extendParams);

    SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
    WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
    SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
    WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));

    SetupLoad3DBase();

    LocalTensor<int32_t> cl0(TPosition::CO1, 0, L0C_ELEMS);

    // SCALAR OPTIMIZATION: uint16_t loop control (reduced from uint64_t in ops-nn)
    uint16_t kL0 = static_cast<uint16_t>(tiling_->kL0);
    uint16_t kL0Iters = static_cast<uint16_t>(CeilDiv(kTotal_, kL0));

    LocalTensor<FmT> al1(TPosition::A1, 0, al1ElemCount_);
    LocalTensor<WtT> bl1(TPosition::B1, bl1OffBytes_, bl1ElemCount_);

    MmadParams mp;
    mp.m = ml0_;
    mp.n = tiling_->singleCoreCo;
    mp.k = kL0;

    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));

    bool firstMmad = true;

    if (tiling_->hasBias && extendParams == nullptr) {
        LoadBiasToBT();
    }

    // SCALAR OPTIMIZATION: incremental posK (1 add/iter) replaces modulo (~30 cycles/iter)
    uint32_t posK = 0;

    for (uint16_t kl0 = 0; kl0 < kL0Iters; kl0++) {
        // SCALAR OPTIMIZATION: uint8_t + bitwise AND replaces uint64_t + modulo
        uint8_t buf = kl0 & 1;
        event_t ev = static_cast<event_t>(buf);

        LocalTensor<FmT> al0(TPosition::A2, buf * AL0_BUF_BYTES / sizeof(FmT),
                              AL0_BUF_ELEMS);
        LocalTensor<WtT> bl0(TPosition::B2, buf * BL0_BUF_BYTES / sizeof(WtT),
                              BL0_BUF_ELEMS);

        WaitFlag<HardEvent::M_MTE1>(ev);

        DoLoadAL0(al1, al0, posK, kL0);
        DoLoadBL0(bl0, bl1, posK, kL0);
        SetFlag<HardEvent::MTE1_M>(ev);
        WaitFlag<HardEvent::MTE1_M>(ev);

        if (firstMmad) {
            mp.cmatrixInitVal = !(tiling_->hasBias);
            mp.cmatrixSource  = (tiling_->hasBias != 0);
            firstMmad = false;
        } else {
            mp.cmatrixInitVal = false;
            mp.cmatrixSource  = false;
        }
        mp.unitFlag = (kl0 == kL0Iters - 1) ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;

        Mmad(cl0, al0, bl0, mp);
        SetFlag<HardEvent::M_MTE1>(ev);

        // SCALAR OPTIMIZATION: 1 add (was 2 modulo + 1 multiply)
        posK += kL0;
    }

    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
    WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));

    DoCopyOut(y, cl0, mIdxStart_, actualM_, ml0_, actualCo_);
}

// ---- Helpers (aligned with Conv2dSmallKernel implementations) ----
template <typename FmT, typename WtT, typename BiasT, typename OutT, typename Out1T>
__aicore__ inline void Conv2dScalarOptKernel<FmT, WtT, BiasT, OutT, Out1T>::LoadFmapL1(GM_ADDR x)
{
    LocalTensor<FmT> al1(TPosition::A1, 0, al1ElemCount_);
    Dn2NzParams p;
    p.dnNum = 1;
    p.nValue = curHiLoadL1_ * orgWin_;
    p.dValue = static_cast<uint32_t>(tiling_->cin);
    p.srcDnMatrixStride = 0;
    p.srcDValue = static_cast<uint32_t>(tiling_->hin * tiling_->win);
    p.dstNzC0Stride = curHiLoadL1_ * orgWin_;
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 0;
    uint64_t gmOff = static_cast<uint64_t>(hiLoadStart_) * orgWin_;
    DataCopy(al1, fmapGm_[gmOff], p);
}

template <typename FmT, typename WtT, typename BiasT, typename OutT, typename Out1T>
__aicore__ inline void Conv2dScalarOptKernel<FmT, WtT, BiasT, OutT, Out1T>::LoadWeightL1(
    GM_ADDR weight)
{
    LocalTensor<WtT> bl1(TPosition::B1, bl1OffBytes_, bl1ElemCount_);
    if (tiling_->nDim == 1) {
        DataCopy(bl1, weightGm_[0], bl1ElemCount_);
    } else {
        uint32_t n1Start = nIdx_ * tiling_->singleCoreCo / GN0;
        uint32_t tileBytes = GN0 * GK0 * sizeof(WtT);
        uint32_t srcGmOff = n1Start * tileBytes;
        uint16_t blkLen = static_cast<uint16_t>((n1PerCore_ * tileBytes) / 32);
        uint16_t srcGap = static_cast<uint16_t>(((n1Total_ - n1PerCore_) * tileBytes) / 32);
        DataCopyParams cp(static_cast<uint16_t>(k1Total_), blkLen, srcGap, 0);
        DataCopy(bl1, weightGm_[srcGmOff], cp);
    }
}

template <typename FmT, typename WtT, typename BiasT, typename OutT, typename Out1T>
__aicore__ inline void Conv2dScalarOptKernel<FmT, WtT, BiasT, OutT, Out1T>::LoadBiasScaleL1(
    GM_ADDR bias, const ExtendParams* extendParams)
{
    if (tiling_->hasBias) {
        LocalTensor<BiasT> biasL1(TPosition::A1, biasL1OffBytes_, tiling_->singleCoreCo);
        DataCopy(biasL1, biasGm_[0], tiling_->singleCoreCo);
    }
}

template <typename FmT, typename WtT, typename BiasT, typename OutT, typename Out1T>
__aicore__ inline void Conv2dScalarOptKernel<FmT, WtT, BiasT, OutT, Out1T>::LoadBiasToBT()
{
    constexpr uint32_t BT_ALIGN = 64;
    uint32_t btElemNum = AlignB(tiling_->singleCoreCo * sizeof(BiasT), BT_ALIGN) / sizeof(int32_t);
    LocalTensor<int32_t> biasBT(TPosition::C2, 0, btElemNum);
    LocalTensor<BiasT> biasL1src(TPosition::A1, biasL1OffBytes_, tiling_->singleCoreCo);
    uint32_t blkCnt = (tiling_->singleCoreCo * sizeof(BiasT) + 31) / 32;
    DataCopyParams cp(1, static_cast<uint16_t>(blkCnt), 0, 0);
    DataCopy(biasBT, biasL1src[0], cp);
}

template <typename FmT, typename WtT, typename BiasT, typename OutT, typename Out1T>
__aicore__ inline void Conv2dScalarOptKernel<FmT, WtT, BiasT, OutT, Out1T>::SetupLoad3DBase()
{
    uint8_t padList[4] = {
        static_cast<uint8_t>(tiling_->padLeft),
        static_cast<uint8_t>(tiling_->padRight),
        static_cast<uint8_t>(padTopL1_),
        static_cast<uint8_t>(padBottomL1_)
    };
    Load3DSetFMatrixCal(curHiLoadL1_, orgWin_, padList);
    Load3DSetPaddingCal(0);

    constexpr uint64_t MASK_6 = 0x3f;
    constexpr uint64_t MASK_8 = 0xff;
    constexpr uint64_t MASK_16 = 0xffff;
    constexpr uint64_t NINTH_BIT_MASK = 0x100;
    constexpr uint8_t KERNELW_OFFSET = 12;
    constexpr uint8_t KERNELH_OFFSET = 20;
    constexpr uint8_t STRIDEH_OFFSET = 6;
    constexpr uint8_t KERNELW_HIGHEST_BIT_OFFSET = 36;
    constexpr uint8_t KERNELH_HIGHEST_BIT_OFFSET = 37;
    constexpr uint8_t DILATIONW_OFFSET = 28;
    constexpr uint8_t DILATIONH_OFFSET = 36;
    constexpr uint8_t CIN_OFFSET = 48;
    constexpr uint8_t MSTEP_OFFSET = 16;
    constexpr uint8_t POSM_OFFSET = 48;

    load3dXtBase_ = ((static_cast<uint64_t>(tiling_->strideW) & MASK_6) << 0) |
                    ((static_cast<uint64_t>(tiling_->kw) & MASK_8) << KERNELW_OFFSET) |
                    ((static_cast<uint64_t>(tiling_->kh) & MASK_8) << KERNELH_OFFSET) |
                    ((static_cast<uint64_t>(tiling_->strideH) & MASK_6) << STRIDEH_OFFSET) |
                    ((static_cast<uint64_t>(tiling_->kw) & NINTH_BIT_MASK) << KERNELW_HIGHEST_BIT_OFFSET) |
                    ((static_cast<uint64_t>(tiling_->kh) & NINTH_BIT_MASK) << KERNELH_HIGHEST_BIT_OFFSET) |
                    ((static_cast<uint64_t>(tiling_->dilationW) & MASK_8) << DILATIONW_OFFSET) |
                    ((static_cast<uint64_t>(tiling_->dilationH) & MASK_8) << DILATIONH_OFFSET) |
                    ((static_cast<uint64_t>(cinAligned_) & MASK_16) << CIN_OFFSET);

    LoadDataRepeatParamWithStride repeatParams(0, 1, 0, static_cast<uint16_t>(ml0_ / GM0));
    SetLoadDataRepeatWithStride(repeatParams);

    uint32_t posM = mIdxStart_ % static_cast<uint32_t>(tiling_->wout);
    load3dXmTmp_ = ((static_cast<uint64_t>(ml0_) & MASK_16) << MSTEP_OFFSET) |
                    ((static_cast<uint64_t>(posM) & MASK_16) << POSM_OFFSET);
}

template <typename FmT, typename WtT, typename BiasT, typename OutT, typename Out1T>
__aicore__ inline void Conv2dScalarOptKernel<FmT, WtT, BiasT, OutT, Out1T>::DoLoadAL0(
    LocalTensor<FmT>& al1, LocalTensor<FmT>& al0, uint32_t kOff, uint16_t curK)
{
    constexpr uint8_t POSK_OFFSET = 32;
    uint64_t xm = static_cast<uint64_t>(curK) |
                  (static_cast<uint64_t>(kOff) << POSK_OFFSET) | load3dXmTmp_;
    Load3DBitModeParam param;
    param.SetConfig0(xm);
    param.SetConfig1(load3dXtBase_);
    LoadData<TPosition::A2, TPosition::A1, FmT>(al0, al1, param);
}

template <typename FmT, typename WtT, typename BiasT, typename OutT, typename Out1T>
__aicore__ inline void Conv2dScalarOptKernel<FmT, WtT, BiasT, OutT, Out1T>::DoLoadBL0(
    LocalTensor<WtT>& bl0, LocalTensor<WtT>& bl1, uint32_t kOff, uint16_t curK)
{
    // SCALAR OPT: uint16_t locals (ops-nn uses uint64_t for kStep/mStep)
    uint16_t kStep = CeilDiv(curK, GK0);
    uint16_t mStep = n1PerCore_;
    Load2DBitModeParam param;
    param.SetMStartPosition(0);
    param.SetKStartPosition(kOff / GK0);
    param.SetMStep(mStep);
    param.SetKStep(kStep);
    param.SetSrcStride(static_cast<int32_t>(n1PerCore_));
    param.SetDstStride(mStep);
    param.SetIfTranspose(false);
    LoadData<TPosition::B2, TPosition::B1, WtT>(bl0, bl1, param);
}

template <typename FmT, typename WtT, typename BiasT, typename OutT, typename Out1T>
__aicore__ inline void Conv2dScalarOptKernel<FmT, WtT, BiasT, OutT, Out1T>::DoCopyOut(
    GM_ADDR y, LocalTensor<int32_t>& cl0,
    uint32_t mOff, uint32_t curM, uint32_t curMAlign, uint32_t actualCo)
{
    FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> fp;
    fp.nSize = actualCo;
    fp.mSize = curM;
    fp.srcStride = curMAlign;
    fp.dstStride = tiling_->hout * tiling_->wout;
    fp.quantPre = QuantMode_t::VDEQF16;
    fp.reluEn = false;
    fp.unitFlag = UNIT_FLAG_ENABLE_WITH_FLIP;
    fp.params.dnNum = 1;
    fp.params.srcNzMatrixStride = 0;
    fp.params.dstDnMatrixStride = 0;
    fp.params.srcNzC0Stride = 1;
    LocalTensor<uint64_t> scaleL1(TPosition::A1, scaleL1OffBytes_, tiling_->singleCoreCo);
    Fixpipe<OutT, int32_t, CFG_COLUMN_MAJOR>(outputGm_[mOff], cl0, scaleL1, fp);
}

#endif  // CONV2D_SCALAR_OPT_KERNEL_H
