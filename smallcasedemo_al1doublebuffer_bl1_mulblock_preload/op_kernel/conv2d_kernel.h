// Conv2D kernel for Atlas A5 (DAV-3510) — KL1 axis, M-outer variant with L1 preload.
// M-axis (outer) → KL1-axis (middle) → kL0-axis (inner).
//   - FMAP L1: 2 buffers, each HiL1 × oriWin × cinL1 (K-split).
//   - Weight L1: full single-core weight buffer.
//   - Preload: first (M, KL1) block loaded before M-loop.
//   - Next-block DMA issued in KL1 loop, overlaps with kL0 compute.
//   - Weight loaded per KL1 block during first M-chunk; reused for later M-chunks.
//   - L0C accumulates across all KL1 blocks within one M-chunk → no GM partials.
//   - cinL1 (kL1) is a multiple of kL0; cinL1 < cinAligned enables multi-block.
//
// Supports INT8->FP16 (with per-channel scale) and FP16->FP16 (no scale).

#ifndef CONV2D_KERNEL_H
#define CONV2D_KERNEL_H

#include "kernel_operator.h"
#include "../op_host/conv2d_ops_tiling.h"

using namespace AscendC;

constexpr uint32_t GN0 = 16;
constexpr uint32_t GM0 = 16;
constexpr uint32_t GK0_INT8 = 32;
constexpr uint32_t GK0_FP16 = 16;

constexpr uint8_t MSTEP_OFFSET = 16;
constexpr uint8_t POSM_OFFSET = 48;
constexpr uint8_t POSK_OFFSET = 32;
constexpr uint8_t STRIDEH_OFFSET = 6;
constexpr uint8_t KERNELW_OFFSET = 12;
constexpr uint8_t KERNELH_OFFSET = 20;
constexpr uint8_t KERNELW_HIGHEST_BIT_OFFSET = 36;
constexpr uint8_t KERNELH_HIGHEST_BIT_OFFSET = 37;
constexpr uint8_t DILATIONW_OFFSET = 28;
constexpr uint8_t DILATIONH_OFFSET = 36;
constexpr uint8_t CIN_OFFSET = 48;
constexpr uint64_t MASK_16 = 0xffff;
constexpr uint64_t MASK_8 = 0xff;
constexpr uint64_t MASK_6 = 0x3f;
constexpr uint64_t NINTH_BIT_MASK = 0x100;

constexpr uint8_t UNIT_FLAG_DISABLE          = 0;
constexpr uint8_t UNIT_FLAG_NO_FINAL_ACCUM   = 2;
constexpr uint8_t UNIT_FLAG_FINAL_ACCUM      = 3;

constexpr uint32_t L0A_SIZE = 64 * 1024;
constexpr uint32_t L0B_SIZE = 64 * 1024;

static constexpr event_t EVT_WBS_DONE      = static_cast<event_t>(0);
static constexpr event_t EVT_FMAP_BUF0     = static_cast<event_t>(1);
static constexpr event_t EVT_FMAP_BUF1     = static_cast<event_t>(2);
static constexpr event_t EVT_CUBE_FIX      = static_cast<event_t>(3);
static constexpr event_t EVT_PRELOAD_DONE  = static_cast<event_t>(4);
static constexpr event_t EVT_NEXT_LOAD_DONE = static_cast<event_t>(5);

__aicore__ inline uint32_t GCeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
__aicore__ inline uint32_t GAlignUp(uint32_t a, uint32_t b) { return GCeilDiv(a, b) * b; }

enum class Conv2dMode { INT8_TO_FP16, FP16_TO_FP16 };

template <Conv2dMode Mode>
struct Conv2dTraits;

template <>
struct Conv2dTraits<Conv2dMode::INT8_TO_FP16> {
    using InputT   = int8_t;
    using WeightT  = int8_t;
    using BiasT    = int32_t;
    using AccumT   = int32_t;
    using OutputT  = half;
    using ScaleT   = uint64_t;
    static constexpr uint32_t GK0 = GK0_INT8;
    static constexpr bool hasScale = true;
};

template <>
struct Conv2dTraits<Conv2dMode::FP16_TO_FP16> {
    using InputT   = half;
    using WeightT  = half;
    using BiasT    = half;
    using AccumT   = float;
    using OutputT  = half;
    using ScaleT   = uint64_t;
    static constexpr uint32_t GK0 = GK0_FP16;
    static constexpr bool hasScale = false;
};

template <Conv2dMode Mode>
class Conv2dSmallKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR filter, GM_ADDR bias,
                                GM_ADDR scale, GM_ADDR y, const Conv2DOpsTiling* tiling);
    __aicore__ inline void Process();

private:
    using Traits = Conv2dTraits<Mode>;
    using InputT   = typename Traits::InputT;
    using WeightT  = typename Traits::WeightT;
    using BiasT    = typename Traits::BiasT;
    using AccumT   = typename Traits::AccumT;
    using OutputT  = typename Traits::OutputT;
    using ScaleT   = typename Traits::ScaleT;
    static constexpr uint32_t GK0 = Traits::GK0;
    static constexpr uint32_t AL0_BUF_BYTES = L0A_SIZE / 2;
    static constexpr uint32_t BL0_BUF_BYTES = L0B_SIZE / 2;
    static constexpr uint32_t AL0_BUF_ELEMS = AL0_BUF_BYTES / sizeof(InputT);
    static constexpr uint32_t BL0_BUF_ELEMS = BL0_BUF_BYTES / sizeof(WeightT);
    static constexpr uint32_t L0C_ELEMS = (256 * 1024) / sizeof(AccumT);

    __aicore__ inline void CalcChunkFmap(uint32_t mOff, uint32_t curM,
                                         uint32_t& curHi, uint32_t& padTop,
                                         uint32_t& padBottom, uint32_t& hiLoadOff);
    __aicore__ inline void LoadFmapL1Chunk(uint32_t bufIdx, uint32_t curHi,
                                           uint32_t hiLoadOff, uint32_t padTop,
                                           uint32_t padBottom, uint32_t cinOff,
                                           uint32_t curCin);
    __aicore__ inline void LoadWeightL1Block(uint32_t kOff, uint32_t curK);
    __aicore__ inline void LoadBiasScaleL1();
    __aicore__ inline void LoadBiasToBT();
    __aicore__ inline void SetupLoad3DForChunk(uint32_t curHi, uint32_t mOff,
                                               uint32_t curM, uint32_t padTop,
                                               uint32_t padBottom, uint32_t curCin);
    __aicore__ inline void DoLoadAL0(LocalTensor<InputT>& al1, LocalTensor<InputT>& al0,
                                      uint32_t kOff, uint32_t curK);
    __aicore__ inline void DoLoadBL0(LocalTensor<WeightT>& bl0, LocalTensor<WeightT>& bl1,
                                      uint32_t kOff, uint32_t curK);
    __aicore__ inline void DoCopyOut(LocalTensor<AccumT>& cl0,
                                      uint32_t mOff, uint32_t curM, uint32_t curMAlign,
                                      uint32_t actualCo);

    const Conv2DOpsTiling* tiling_;
    bool coreActive_;

    uint32_t batchIdx_, nIdx_, mIdx_;
    uint32_t mIdxStart_, actualM_, ml0_, totalM_, hoL0_;
    uint32_t singleCoreCo_, actualCo_, n1PerCore_, n1Total_, k1Total_, kTotal_;
    uint32_t cinAligned_, coutAligned_, orgWin_, orgWo_;
    uint32_t kh_, kw_;

    uint32_t cinL1_, cinL1Blocks_;

    // L1 layout: [FMAP buf0 | FMAP buf1 | weight (full) | bias | (scale)]
    uint32_t al1BufBytes_, al1ElemPerBuf_;
    uint32_t bl1OffBytes_, bl1ElemCount_;
    uint32_t biasL1OffBytes_, scaleL1OffBytes_;

    uint64_t load3dXtNoCin_, load3dXmTmp_;

    GlobalTensor<InputT>   fmapGm_;
    GlobalTensor<WeightT>  filterGm_;
    GlobalTensor<BiasT>    biasGm_;
    GlobalTensor<ScaleT>   scaleGm_;
    GlobalTensor<OutputT>  outputGm_;
};

template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernel<Mode>::Init(
    GM_ADDR x, GM_ADDR filter, GM_ADDR bias,
    GM_ADDR scale, GM_ADDR y, const Conv2DOpsTiling* tiling)
{
    tiling_ = tiling;
    const auto& ri = tiling_->runInfo;
    const auto& at = tiling_->apiTiling;

    uint32_t blockIdx = GetBlockIdx();
    uint32_t totalBlocks = ri.batchDim * ri.nDim * ri.hoDim;
    if (blockIdx >= totalBlocks) { coreActive_ = false; return; }
    coreActive_ = true;

    uint32_t nxm = ri.nDim * ri.hoDim;
    batchIdx_ = blockIdx / nxm;
    uint32_t rem = blockIdx % nxm;
    nIdx_ = rem / ri.hoDim;
    mIdx_ = rem % ri.hoDim;
    
    cinAligned_ = GAlignUp(at.singleCoreCi, GK0);
    coutAligned_ = GAlignUp(ri.cout, GN0);
    singleCoreCo_ = at.singleCoreCo;
    orgWin_ = static_cast<uint32_t>(ri.win);
    orgWo_  = static_cast<uint32_t>(ri.wout);
    kh_ = ri.kh;
    kw_ = ri.kw;

    {
        uint32_t coutStart = nIdx_ * singleCoreCo_;
        if (coutStart >= ri.cout) actualCo_ = 0;
        else if (coutStart + singleCoreCo_ > ri.cout) actualCo_ = ri.cout - coutStart;
        else actualCo_ = singleCoreCo_;
    }

    totalM_ = static_cast<uint32_t>(ri.hout * ri.wout);
    uint32_t singleCoreM = static_cast<uint32_t>(at.singleCoreHo);
    mIdxStart_ = mIdx_ * singleCoreM;
    if (mIdxStart_ >= totalM_) { coreActive_ = false; return; }
    actualM_ = singleCoreM;
    if (mIdxStart_ + actualM_ > totalM_) actualM_ = totalM_ - mIdxStart_;
    ml0_ = GAlignUp(actualM_, GM0);
    hoL0_ = at.hoL0;
    if (hoL0_ == 0) hoL0_ = ml0_;

    kTotal_ = cinAligned_ * kh_ * kw_;
    n1PerCore_ = singleCoreCo_ / GN0;
    n1Total_ = coutAligned_ / GN0;
    k1Total_ = GCeilDiv(kTotal_, GK0);

    cinL1_ = at.kL1;
    if (cinL1_ == 0 || cinL1_ >= cinAligned_) cinL1_ = cinAligned_;
    cinL1Blocks_ = GCeilDiv(cinAligned_, cinL1_);

    uint32_t maxHoRelEnd = (hoL0_ + orgWo_ - 2) / orgWo_;
    uint32_t maxHiL1 = maxHoRelEnd * ri.strideH + ri.dilationH * (ri.kh - 1)
                       + at.padTop + 1;
    uint32_t hinFull = static_cast<uint32_t>(ri.hin) + at.padTop + at.padBottom;
    if (maxHiL1 > hinFull) maxHiL1 = hinFull;

    al1ElemPerBuf_ = maxHiL1 * orgWin_ * cinL1_;
    al1BufBytes_   = al1ElemPerBuf_ * sizeof(InputT);

    bl1OffBytes_  = 2 * al1BufBytes_;
    bl1ElemCount_ = k1Total_ * n1PerCore_ * GN0 * GK0;
    uint32_t afterBl1 = bl1OffBytes_ + bl1ElemCount_ * sizeof(WeightT);
    biasL1OffBytes_ = GAlignUp(afterBl1, 32);

    if constexpr (Traits::hasScale) {
        uint32_t afterBias = biasL1OffBytes_ + singleCoreCo_ * sizeof(BiasT);
        scaleL1OffBytes_ = GAlignUp(afterBias, 32);
    }

    uint64_t batchFmapOff = static_cast<uint64_t>(batchIdx_) * ri.cin * ri.hin * ri.win;
    uint64_t hwOut = static_cast<uint64_t>(ri.hout) * ri.wout;
    uint64_t batchOutOff = static_cast<uint64_t>(batchIdx_) * ri.cout * hwOut;
    uint64_t nOutOff = static_cast<uint64_t>(nIdx_) * singleCoreCo_ * hwOut;

    fmapGm_.SetGlobalBuffer(reinterpret_cast<__gm__ InputT*>(x) + batchFmapOff,
                            ri.cin * ri.hin * ri.win);
    filterGm_.SetGlobalBuffer(reinterpret_cast<__gm__ WeightT*>(filter),
                              k1Total_ * n1Total_ * GN0 * GK0);
    uint32_t bsOff = nIdx_ * singleCoreCo_;
    biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ BiasT*>(bias) + bsOff, actualCo_);
    if constexpr (Traits::hasScale)
        scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ScaleT*>(scale) + bsOff, actualCo_);
    outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT*>(y) + batchOutOff + nOutOff,
                              actualCo_ * hwOut);
}

template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernel<Mode>::CalcChunkFmap(
    uint32_t mOff, uint32_t curM,
    uint32_t& curHi, uint32_t& padTop,
    uint32_t& padBottom, uint32_t& hiLoadOff)
{
    const auto& ri = tiling_->runInfo;
    const auto& at = tiling_->apiTiling;

    uint32_t hoStart = (mIdxStart_ + mOff) / orgWo_;
    uint32_t hoEnd   = (mIdxStart_ + mOff + curM - 1) / orgWo_;
    uint32_t hoRelEnd = hoEnd - hoStart;

    uint32_t hiStart = hoStart * ri.strideH;
    uint32_t hiEnd   = hoEnd * ri.strideH + ri.dilationH * (ri.kh - 1);
    uint32_t hinVal  = static_cast<uint32_t>(ri.hin);

    if (hiStart < at.padTop) {
        padTop    = at.padTop - hiStart;
        hiLoadOff = 0;
    } else {
        padTop    = 0;
        hiLoadOff = hiStart - at.padTop;
    }

    uint32_t needHi = hoRelEnd * ri.strideH + ri.dilationH * (ri.kh - 1) + padTop + 1;
    uint32_t maxGmRows = hinVal - hiLoadOff;
    curHi = (needHi < maxGmRows) ? needHi : maxGmRows;
    padBottom = 0;
}

template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernel<Mode>::LoadFmapL1Chunk(
    uint32_t bufIdx, uint32_t curHi, uint32_t hiLoadOff,
    uint32_t padTop, uint32_t padBottom, uint32_t cinOff, uint32_t curCin)
{
    const auto& ri = tiling_->runInfo;

    uint32_t loadRows  = curHi - padBottom;
    uint32_t elemCount = curHi * orgWin_ * curCin;
    uint32_t hinVal    = static_cast<uint32_t>(ri.hin);
    if (hiLoadOff + loadRows > hinVal) loadRows = hinVal - hiLoadOff;

    uint32_t bufByteOff = bufIdx * al1BufBytes_;
    LocalTensor<InputT> al1(TPosition::A1, bufByteOff, elemCount);

    Dn2NzParams p;
    p.dnNum = 1;
    p.nValue = curHi * orgWin_;
    p.dValue = curCin;
    p.srcDnMatrixStride = 0;
    p.srcDValue = static_cast<uint32_t>(ri.hin * ri.win);
    p.dstNzC0Stride = curHi * orgWin_;
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 0;

    uint64_t gmOff = static_cast<uint64_t>(cinOff) * static_cast<uint64_t>(tiling_->runInfo.hin) * static_cast<uint64_t>(tiling_->runInfo.win) + static_cast<uint64_t>(hiLoadOff) * orgWin_;
    DataCopy(al1, fmapGm_[gmOff], p);
}

template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernel<Mode>::LoadWeightL1Block(uint32_t kOff, uint32_t curK)
{
    const auto& ri = tiling_->runInfo;
    uint32_t k1Block = GCeilDiv(curK, GK0);
    uint32_t k1Start = kOff / GK0;
    uint32_t elemCount = k1Block * n1PerCore_ * GN0 * GK0;

    uint32_t l1ByteOff = bl1OffBytes_ + k1Start * n1PerCore_ * GN0 * GK0 * sizeof(WeightT);
    LocalTensor<WeightT> bl1(TPosition::B1, l1ByteOff, elemCount);

    if (ri.nDim == 1) {
        uint32_t gmOff = k1Start * n1Total_ * GN0 * GK0;
        DataCopy(bl1, filterGm_[gmOff], elemCount);
    } else {
        uint32_t n1Start = nIdx_ * n1PerCore_;
        uint32_t tileBytes = GN0 * GK0 * sizeof(WeightT);
        uint32_t srcGmOff = k1Start * n1Total_ * GN0 * GK0 + n1Start * GN0 * GK0;
        uint16_t blkLen = static_cast<uint16_t>((n1PerCore_ * tileBytes) / 32);
        uint16_t srcGap = static_cast<uint16_t>(((n1Total_ - n1PerCore_) * tileBytes) / 32);
        DataCopyParams cp(static_cast<uint16_t>(k1Block), blkLen, srcGap, 0);
        DataCopy(bl1, filterGm_[srcGmOff], cp);
    }
}

template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernel<Mode>::LoadBiasScaleL1()
{
    constexpr uint32_t PAD_ALIGN = 32;
    constexpr uint32_t BIAS_EL_BYTES = sizeof(BiasT);

    if (tiling_->runInfo.hasBias && actualCo_ > 0) {
        LocalTensor<BiasT> biasL1(TPosition::A1, biasL1OffBytes_, singleCoreCo_);
        uint16_t burstLen = static_cast<uint16_t>(actualCo_ * BIAS_EL_BYTES);
        uint8_t rPad = static_cast<uint8_t>(GAlignUp(actualCo_ * BIAS_EL_BYTES, PAD_ALIGN)
                                            / BIAS_EL_BYTES - actualCo_);
        DataCopyParams bcp(1, burstLen, 0, 0);
        DataCopyPadParams bpp(true, 0, rPad, 0);
        DataCopyPad<BiasT>(biasL1, biasGm_[0], bcp, bpp);
    }

    if constexpr (Traits::hasScale) {
        if (actualCo_ > 0) {
            constexpr uint32_t SC_EL_BYTES = sizeof(ScaleT);
            LocalTensor<ScaleT> scaleL1(TPosition::A1, scaleL1OffBytes_, singleCoreCo_);
            uint16_t burstLen = static_cast<uint16_t>(actualCo_ * SC_EL_BYTES);
            uint8_t rPad = static_cast<uint8_t>(GAlignUp(actualCo_ * SC_EL_BYTES, PAD_ALIGN)
                                                / SC_EL_BYTES - actualCo_);
            DataCopyParams scp(1, burstLen, 0, 0);
            DataCopyPadParams spp(true, 0, rPad, 0);
            DataCopyPad<ScaleT>(scaleL1, scaleGm_[0], scp, spp);
        }
    }
}

template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernel<Mode>::LoadBiasToBT()
{
    constexpr uint32_t BT_ALIGN = 64;
    uint32_t btElemNum = GAlignUp(singleCoreCo_ * sizeof(AccumT), BT_ALIGN) / sizeof(AccumT);
    LocalTensor<AccumT> biasBT(TPosition::C2, 0, btElemNum);
    LocalTensor<BiasT> biasL1src(TPosition::A1, biasL1OffBytes_, singleCoreCo_);
    uint32_t blkCnt = (singleCoreCo_ * sizeof(BiasT) + 31) / 32;
    DataCopyParams cp(1, static_cast<uint16_t>(blkCnt), 0, 0);
    DataCopy(biasBT, biasL1src[0], cp);
}

template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernel<Mode>::SetupLoad3DForChunk(
    uint32_t curHi, uint32_t mOff, uint32_t curM,
    uint32_t padTop, uint32_t padBottom, uint32_t curCin)
{
    const auto& ri = tiling_->runInfo;
    const auto& at = tiling_->apiTiling;

    Load3DSetPaddingCal(0);

    uint8_t padList[4] = {
        static_cast<uint8_t>(at.padLeft),
        static_cast<uint8_t>(at.padRight),
        static_cast<uint8_t>(padTop),
        static_cast<uint8_t>(255)
    };
    Load3DSetFMatrixCal(curHi, orgWin_, padList);

    uint32_t curMAlign = GAlignUp(curM, GM0);
    uint32_t firstOutCol = (mIdxStart_ + mOff) % orgWo_;

    load3dXmTmp_ = ((static_cast<uint64_t>(curMAlign) & MASK_16) << MSTEP_OFFSET) |
                    ((static_cast<uint64_t>(firstOutCol) & MASK_16) << POSM_OFFSET);

    load3dXtNoCin_ = ((static_cast<uint64_t>(ri.strideW) & MASK_6) << 0) |
                     ((static_cast<uint64_t>(ri.kw) & MASK_8) << KERNELW_OFFSET) |
                     ((static_cast<uint64_t>(ri.kh) & MASK_8) << KERNELH_OFFSET) |
                     ((static_cast<uint64_t>(ri.strideH) & MASK_6) << STRIDEH_OFFSET) |
                     ((static_cast<uint64_t>(ri.kw) & NINTH_BIT_MASK) << KERNELW_HIGHEST_BIT_OFFSET) |
                     ((static_cast<uint64_t>(ri.kh) & NINTH_BIT_MASK) << KERNELH_HIGHEST_BIT_OFFSET) |
                     ((static_cast<uint64_t>(ri.dilationW) & MASK_8) << DILATIONW_OFFSET) |
                     ((static_cast<uint64_t>(ri.dilationH) & MASK_8) << DILATIONH_OFFSET) |
                     ((static_cast<uint64_t>(curCin) & MASK_16) << CIN_OFFSET);

    SetLoadDataRepeatWithStride(
        LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(curMAlign / GM0)));
}

template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernel<Mode>::DoLoadAL0(
    LocalTensor<InputT>& al1, LocalTensor<InputT>& al0, uint32_t kOff, uint32_t curK)
{
    uint64_t posK = kOff;
    uint64_t xm = static_cast<uint64_t>(curK) | (posK << POSK_OFFSET) | load3dXmTmp_;
    Load3DBitModeParam param;
    param.SetConfig0(xm);
    param.SetConfig1(load3dXtNoCin_);
    LoadData<TPosition::A2, TPosition::A1, InputT>(al0, al1, param);
}

template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernel<Mode>::DoLoadBL0(
    LocalTensor<WeightT>& bl0, LocalTensor<WeightT>& bl1, uint32_t kOff, uint32_t curK)
{
    uint32_t kStep = GCeilDiv(curK, GK0);
    uint32_t mStep = n1PerCore_;
    Load2DBitModeParam param;
    param.SetMStartPosition(0);
    param.SetKStartPosition(kOff / GK0);
    param.SetMStep(static_cast<uint16_t>(mStep));
    param.SetKStep(static_cast<uint16_t>(kStep));
    param.SetSrcStride(static_cast<int32_t>(n1PerCore_));
    param.SetDstStride(static_cast<uint16_t>(mStep));
    param.SetIfTranspose(false);
    LoadData<TPosition::B2, TPosition::B1, WeightT>(bl0, bl1, param);
}

template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernel<Mode>::DoCopyOut(
    LocalTensor<AccumT>& cl0, uint32_t mOff, uint32_t curM, uint32_t curMAlign,
    uint32_t actualCo)
{
    const auto& ri = tiling_->runInfo;
    uint64_t hwOut = static_cast<uint64_t>(ri.hout) * ri.wout;

    FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> fp;
    fp.nSize = actualCo;
    fp.mSize = curM;
    fp.srcStride = curMAlign;
    fp.dstStride = static_cast<uint32_t>(hwOut);
    fp.reluEn = false;
    fp.unitFlag = UNIT_FLAG_FINAL_ACCUM;
    fp.params.dnNum = 1;
    fp.params.srcNzMatrixStride = 0;
    fp.params.dstDnMatrixStride = 0;
    fp.params.srcNzC0Stride = 1;

    if constexpr (Traits::hasScale) {
        fp.quantPre = QuantMode_t::VDEQF16;
        LocalTensor<ScaleT> scaleL1(TPosition::A1, scaleL1OffBytes_, singleCoreCo_);
        Fixpipe<OutputT, AccumT, CFG_COLUMN_MAJOR>(outputGm_[mIdxStart_ + mOff], cl0, scaleL1, fp);
    } else {
        fp.quantPre = QuantMode_t::F322F16;
        fp.deqScalar = 1065353216UL;
        Fixpipe<OutputT, AccumT, CFG_COLUMN_MAJOR>(outputGm_[mIdxStart_ + mOff], cl0, fp);
    }
}

template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernel<Mode>::Process()
{
    if (!coreActive_ || actualCo_ == 0) return;
    const auto& ri = tiling_->runInfo;
    const auto& at = tiling_->apiTiling;

    LoadBiasScaleL1();
    SetFlag<HardEvent::MTE2_MTE1>(EVT_WBS_DONE);
    WaitFlag<HardEvent::MTE2_MTE1>(EVT_WBS_DONE);

    SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
    WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));

    uint32_t kL0 = at.kL0;
    uint32_t kL0Iters = GCeilDiv(kTotal_, kL0);
    uint32_t kernelHxW = kh_ * kw_;

    LocalTensor<WeightT> bl1Full(TPosition::B1, bl1OffBytes_, bl1ElemCount_);

    // Prime L1 handshake: both buffers free for MTE2 to write.
    SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
    SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);

    // ---- Preload first block (M=0, KL1=0) ----
    uint32_t preloadMOff = 0;
    uint32_t preloadCurM = (hoL0_ < actualM_) ? hoL0_ : actualM_;
    uint32_t preloadCurHi, preloadPadTop, preloadPadBottom, preloadHiLoadOff;
    CalcChunkFmap(preloadMOff, preloadCurM, preloadCurHi,
                  preloadPadTop, preloadPadBottom, preloadHiLoadOff);

    uint32_t firstCinOff = 0;
    uint32_t firstCurCin = (cinL1_ < cinAligned_) ? cinL1_ : cinAligned_;
    WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
    LoadFmapL1Chunk(0, preloadCurHi, preloadHiLoadOff, preloadPadTop,
                    preloadPadBottom, firstCinOff, firstCurCin);
    LoadWeightL1Block(0, firstCurCin * kernelHxW);
    SetFlag<HardEvent::MTE2_MTE1>(EVT_PRELOAD_DONE);

    // ---- M-axis outer loop ----
    for (uint32_t mOff = 0; mOff < actualM_; mOff += hoL0_) {
        uint32_t curM = hoL0_;
        if (mOff + curM > actualM_) curM = actualM_ - mOff;

        uint32_t curHi, padTop, padBottom, hiLoadOff;
        CalcChunkFmap(mOff, curM, curHi, padTop, padBottom, hiLoadOff);

        uint32_t curMAlign = GAlignUp(curM, GM0);
        LocalTensor<AccumT> cl0(TPosition::CO1, 0, L0C_ELEMS);

        MmadParams mp;
        mp.m = curMAlign;
        mp.n = singleCoreCo_;
        bool firstMmad = true;

        // Prime L0 ping-pong events.
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));

        // ---- KL1 middle loop with L1 preload ----
        for (uint32_t kl1 = 0; kl1 < cinL1Blocks_; kl1++) {
            uint32_t cinOff = kl1 * cinL1_;
            uint32_t curCin = cinL1_;
            if (cinOff + curCin > cinAligned_) curCin = cinAligned_ - cinOff;
            uint32_t kOff = cinOff * kernelHxW;
            uint32_t curKL1 = curCin * kernelHxW;

            uint32_t kl1Buf = kl1 % 2;
            event_t   curEv = (kl1Buf == 0) ? EVT_FMAP_BUF0 : EVT_FMAP_BUF1;

            // Wait for current block data to be ready in L1.
            if (mOff == 0 && kl1 == 0) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVT_PRELOAD_DONE);
            } else {
                WaitFlag<HardEvent::MTE2_MTE1>(EVT_NEXT_LOAD_DONE);
            }

            // Determine next block and start DMA (overlaps with compute).
            uint32_t nextKl1 = kl1 + 1;
            uint32_t nextMOff = mOff;
            bool hasNext = false;
            uint32_t nxtCurHi = curHi, nxtPadTop = padTop;
            uint32_t nxtPadBottom = padBottom, nxtHiLoadOff = hiLoadOff;

            if (nextKl1 < cinL1Blocks_) {
                hasNext = true;
            } else if (mOff + hoL0_ < actualM_) {
                nextKl1 = 0;
                nextMOff = mOff + hoL0_;
                hasNext = true;
                uint32_t nxtCurM = (nextMOff + hoL0_ <= actualM_)
                                   ? hoL0_ : actualM_ - nextMOff;
                CalcChunkFmap(nextMOff, nxtCurM, nxtCurHi,
                              nxtPadTop, nxtPadBottom, nxtHiLoadOff);
            }

            if (hasNext) {
                uint32_t nextBuf = 1 - kl1Buf;
                event_t   nextEv = (nextBuf == 0) ? EVT_FMAP_BUF0 : EVT_FMAP_BUF1;
                uint32_t nextCinOff = nextKl1 * cinL1_;
                uint32_t nextCurCin = cinL1_;
                if (nextCinOff + nextCurCin > cinAligned_)
                    nextCurCin = cinAligned_ - nextCinOff;

                WaitFlag<HardEvent::MTE1_MTE2>(nextEv);
                LoadFmapL1Chunk(nextBuf, nxtCurHi, nxtHiLoadOff, nxtPadTop,
                                nxtPadBottom, nextCinOff, nextCurCin);
                if (mOff == 0 && nextMOff == 0) {
                    uint32_t nextKOff = nextCinOff * kernelHxW;
                    uint32_t nextCurKL1 = nextCurCin * kernelHxW;
                    LoadWeightL1Block(nextKOff, nextCurKL1);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVT_NEXT_LOAD_DONE);
            }

            // ---- Compute current block (kL0 inner loop) ----
            SetupLoad3DForChunk(curHi, mOff, curM, padTop, padBottom, curCin);

            uint32_t al1ElemCount = curHi * orgWin_ * curCin;
            uint32_t al1BufOff    = kl1Buf * al1BufBytes_;
            LocalTensor<InputT> al1(TPosition::A1, al1BufOff, al1ElemCount);

            uint32_t kl0Start = kOff / kL0;
            uint32_t kl0End   = GCeilDiv(kOff + curKL1, kL0);
            if (kl0End > kL0Iters) kl0End = kL0Iters;

            for (uint32_t kl0 = kl0Start; kl0 < kl0End; kl0++) {
                uint32_t kOffInner = kl0 * kL0;
                uint32_t curKInner = kL0;
                if (kOffInner + curKInner > kOff + curKL1)
                    curKInner = kOff + curKL1 - kOffInner;

                uint32_t lbuf = kl0 % 2;
                event_t lev = static_cast<event_t>(lbuf);

                LocalTensor<InputT>  al0(TPosition::A2, lbuf * AL0_BUF_BYTES, AL0_BUF_ELEMS);
                LocalTensor<WeightT> bl0(TPosition::B2, lbuf * BL0_BUF_BYTES, BL0_BUF_ELEMS);

                WaitFlag<HardEvent::M_MTE1>(lev);

                if (mOff == 0 && kl1 == 0 && kl0 == 0 && tiling_->runInfo.hasBias) {
                    LoadBiasToBT();
                }

                DoLoadAL0(al1, al0, kOffInner - kOff, curKInner);
                DoLoadBL0(bl0, bl1Full, kOffInner, curKInner);
                SetFlag<HardEvent::MTE1_M>(lev);
                WaitFlag<HardEvent::MTE1_M>(lev);

                if (firstMmad) {
                    mp.cmatrixInitVal = !(tiling_->runInfo.hasBias);
                    mp.cmatrixSource  = (tiling_->runInfo.hasBias != 0);
                    firstMmad = false;
                } else {
                    mp.cmatrixInitVal = false;
                    mp.cmatrixSource  = false;
                }

                bool isLast = (kl1 == cinL1Blocks_ - 1) && (kl0 == kl0End - 1);
                mp.unitFlag = isLast ? UNIT_FLAG_FINAL_ACCUM
                                     : UNIT_FLAG_NO_FINAL_ACCUM;
                mp.k = curKInner;

                Mmad(cl0, al0, bl0, mp);
                SetFlag<HardEvent::M_MTE1>(lev);
            }

            // Signal MTE2 that current buffer is consumed (free for reuse).
            SetFlag<HardEvent::MTE1_MTE2>(curEv);
        }

        // Drain L0 pipeline.
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));

        DoCopyOut(cl0, mOff, curM, curMAlign, actualCo_);
    }

    // Drain L1 pipeline.
    WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
    WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);
}
       

using Conv2dSmallKernelInt8 = Conv2dSmallKernel<Conv2dMode::INT8_TO_FP16>;
using Conv2dSmallKernelFp16 = Conv2dSmallKernel<Conv2dMode::FP16_TO_FP16>;

#endif
