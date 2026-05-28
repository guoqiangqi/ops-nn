// Conv2D kernel for Atlas A5 (DAV-3510) — L1 double-buffer variant.
// Compared to the fullload variant:
//   - FMAP is NOT fully loaded in L1; partial loads use double buffering.
//   - Weight / bias / scale loaded once, share pipeline ID 0.
//   - FMAP L1 loads use two pipeline IDs (1 and 2) for ping-pong overlap.
//   - Entered when singleCoreM is a multiple of hoL0 (no M-tail within core).
// L0 ping-pong (K-axis) is unchanged.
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

// L1 double-buffer pipeline IDs (event_t values for MTE2_MTE1)
static constexpr event_t EVT_WBS_DONE     = static_cast<event_t>(0);  // weight/bias/scale
static constexpr event_t EVT_FMAP_BUF0    = static_cast<event_t>(1);  // FMAP L1 buffer 0
static constexpr event_t EVT_FMAP_BUF1    = static_cast<event_t>(2);  // FMAP L1 buffer 1
static constexpr event_t EVT_CUBE_FIX     = static_cast<event_t>(3);

__aicore__ inline uint32_t GCeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
__aicore__ inline uint32_t GAlignUp(uint32_t a, uint32_t b) { return GCeilDiv(a, b) * b; }

// ---- Conv2d mode traits ----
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

    // Per-chunk FMAP helper: compute hiL1 / pad / GM offset for [mOff, mOff+curM).
    __aicore__ inline void CalcChunkFmap(uint32_t mOff, uint32_t curM,
                                         uint32_t& curHi, uint32_t& padTop,
                                         uint32_t& padBottom, uint32_t& hiLoadOff);
    __aicore__ inline void LoadFmapL1Chunk(uint32_t bufIdx, uint32_t curHi,
                                           uint32_t hiLoadOff, uint32_t padTop,
                                           uint32_t padBottom);
    __aicore__ inline void LoadWeightL1();
    __aicore__ inline void LoadBiasScaleL1();
    __aicore__ inline void LoadBiasToBT();
    __aicore__ inline void SetupLoad3DInvariant();
    __aicore__ inline void SetupLoad3DForChunk(uint32_t curHi, uint32_t mOff,
                                               uint32_t curM, uint32_t padTop,
                                               uint32_t padBottom);
    __aicore__ inline void DoLoadAL0(LocalTensor<InputT>& al1, LocalTensor<InputT>& al0,
                                      uint32_t kOff, uint32_t curK);
    __aicore__ inline void DoLoadBL0(LocalTensor<WeightT>& bl0, LocalTensor<WeightT>& bl1,
                                      uint32_t kOff, uint32_t curK);
    __aicore__ inline void DoCopyOut(LocalTensor<AccumT>& cl0,
                                      uint32_t mOff, uint32_t curM, uint32_t curMAlign,
                                      uint32_t actualCo);

    const Conv2DOpsTiling* tiling_;
    bool coreActive_;

    uint32_t batchIdx_;
    uint32_t nIdx_;
    uint32_t mIdx_;

    uint32_t mIdxStart_;
    uint32_t actualM_;
    uint32_t ml0_;
    uint32_t totalM_;
    uint32_t hoL0_;

    uint32_t singleCoreCo_;
    uint32_t actualCo_;
    uint32_t n1PerCore_;
    uint32_t n1Total_;
    uint32_t k1Total_;
    uint32_t kTotal_;

    uint32_t cinAligned_;
    uint32_t coutAligned_;
    uint32_t orgWin_;
    uint32_t orgWo_;

    // L1 layout: [FMAP buf0 | FMAP buf1 | weight | bias | (scale)]
    uint32_t al1BufBytes_;       // bytes per FMAP buffer (= al1ElemCountPerBuf_ * sizeof(InputT))
    uint32_t al1ElemPerBuf_;     // max elements per FMAP buffer (hiL1_max * orgWin_ * cinAligned_)
    uint32_t bl1OffBytes_;
    uint32_t bl1ElemCount_;
    uint32_t biasL1OffBytes_;
    uint32_t scaleL1OffBytes_;

    uint64_t load3dXtBase_;
    uint64_t load3dXmTmp_;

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

    cinAligned_ = at.singleCoreCi;
    coutAligned_ = GAlignUp(ri.cout, GN0);
    singleCoreCo_ = at.singleCoreCo;
    orgWin_ = static_cast<uint32_t>(ri.win);
    orgWo_  = static_cast<uint32_t>(ri.wout);

    // N-tail
    {
        uint32_t coutStart = nIdx_ * singleCoreCo_;
        if (coutStart >= ri.cout) {
            actualCo_ = 0;
        } else if (coutStart + singleCoreCo_ > ri.cout) {
            actualCo_ = ri.cout - coutStart;
        } else {
            actualCo_ = singleCoreCo_;
        }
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

    kTotal_ = cinAligned_ * ri.kh * ri.kw;
    n1PerCore_ = singleCoreCo_ / GN0;
    n1Total_ = coutAligned_ / GN0;
    k1Total_ = GCeilDiv(kTotal_, GK0);

    // Compute max per-chunk hiL1 for L1 buffer sizing.
    // Worst-case relative output-row span: (hoL0_ + orgWo_ - 2) / orgWo_
    // (a chunk starting at the last column of a row spans the most rows).
    uint32_t maxHoRelEnd = (hoL0_ + orgWo_ - 2) / orgWo_;
    uint32_t maxHiL1 = maxHoRelEnd * ri.strideH + ri.dilationH * (ri.kh - 1)
                       + at.padTop + 1;
    uint32_t hinFull = static_cast<uint32_t>(ri.hin) + at.padTop + at.padBottom;
    if (maxHiL1 > hinFull) maxHiL1 = hinFull;

    al1ElemPerBuf_ = maxHiL1 * orgWin_ * cinAligned_;
    al1BufBytes_   = al1ElemPerBuf_ * sizeof(InputT);

    // L1 layout: [fmap buf0 | fmap buf1 | weight | bias | (scale)]
    bl1OffBytes_  = 2 * al1BufBytes_;
    bl1ElemCount_ = k1Total_ * n1PerCore_ * GN0 * GK0;
    uint32_t afterBl1 = bl1OffBytes_ + bl1ElemCount_ * sizeof(WeightT);
    biasL1OffBytes_ = GAlignUp(afterBl1, 32);

    if constexpr (Traits::hasScale) {
        uint32_t afterBias = biasL1OffBytes_ + singleCoreCo_ * sizeof(BiasT);
        scaleL1OffBytes_ = GAlignUp(afterBias, 32);
    }

    // GM pointers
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
    if constexpr (Traits::hasScale) {
        scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ ScaleT*>(scale) + bsOff, actualCo_);
    }
    outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT*>(y) + batchOutOff + nOutOff,
                              actualCo_ * hwOut);
}

// Compute per-chunk FMAP L1 parameters for chunk-relative Load3D coordinates.
// In this mode each L1 buffer represents a standalone input image whose
// row 0 maps to the chunk's first needed GM row.  posM is relative
// (first output column within the chunk's first output row).
//
// curHi      = rows in the L1 buffer (must cover the full conv window at the
//              chunk's last output row, including pad rows at top / bottom)
// padTop     = padding rows above the valid image within this buffer
// padBottom  = padding rows below the valid image within this buffer
// hiLoadOff  = GM row offset for DataCopy (first valid GM row for this chunk)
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
    uint32_t hoRelEnd = hoEnd - hoStart;  // last output row, relative to chunk

    uint32_t hiStart = hoStart * ri.strideH;
    uint32_t hiEnd   = hoEnd * ri.strideH + ri.dilationH * (ri.kh - 1);
    uint32_t hinVal  = static_cast<uint32_t>(ri.hin);

    // Top padding.
    if (hiStart < at.padTop) {
        padTop    = at.padTop - hiStart;
        hiLoadOff = 0;
    } else {
        padTop    = 0;
        hiLoadOff = hiStart - at.padTop;
    }

    // Buffer height: enough rows to cover the full convolution window at the
    // last relative output row, capped by the valid GM range.
    uint32_t needHi = hoRelEnd * ri.strideH + ri.dilationH * (ri.kh - 1) + padTop + 1;
    uint32_t maxGmRows = hinVal - hiLoadOff;
    curHi = (needHi < maxGmRows) ? needHi : maxGmRows;
    // No virtual padding — Load3D edge-replicates the last valid row when
    // the convolution window extends beyond the buffer.
    padBottom = 0;
}

// Load one FMAP chunk into the specified L1 double-buffer.
// bufIdx: 0 or 1.  Only valid GM rows are copied; virtual padding rows
// (beyond the image) are left uninitialised — Load3D never reads them.
template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernel<Mode>::LoadFmapL1Chunk(
    uint32_t bufIdx, uint32_t curHi, uint32_t hiLoadOff,
    uint32_t padTop, uint32_t padBottom)
{
    const auto& ri = tiling_->runInfo;

    uint32_t loadRows  = curHi - padBottom;          // only valid image rows
    uint32_t elemCount = curHi * orgWin_ * cinAligned_;  // full buffer (with pad rows)
    uint32_t hinVal    = static_cast<uint32_t>(ri.hin);
    if (hiLoadOff + loadRows > hinVal) loadRows = hinVal - hiLoadOff;

    // Data always at buffer base.  The Load3D FMatrixCal padTop / padBottom
    // values tell the hardware which rows are padding — no offset needed.
    uint32_t bufByteOff = bufIdx * al1BufBytes_;
    LocalTensor<InputT> al1(TPosition::A1, bufByteOff, elemCount);

    // Use curHi (full buffer height) for both nValue and dstNzC0Stride so
    // the Nz layout has no gaps.  The padding row(s) at the bottom are
    // filled from GM (which may contain unrelated channel data), but Load3D
    // never reads them thanks to padBottom edge replication.
    Dn2NzParams p;
    p.dnNum = 1;
    p.nValue = curHi * orgWin_;
    p.dValue = cinAligned_;
    p.srcDnMatrixStride = 0;
    p.srcDValue = static_cast<uint32_t>(ri.hin * ri.win);
    p.dstNzC0Stride = curHi * orgWin_;
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 0;

    uint64_t gmOff = static_cast<uint64_t>(hiLoadOff) * orgWin_;
    DataCopy(al1, fmapGm_[gmOff], p);
}

template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernel<Mode>::LoadWeightL1()
{
    LocalTensor<WeightT> bl1(TPosition::B1, bl1OffBytes_, bl1ElemCount_);
    const auto& ri = tiling_->runInfo;

    if (ri.nDim == 1) {
        DataCopy(bl1, filterGm_[0], bl1ElemCount_);
    } else {
        uint32_t n1Start = nIdx_ * n1PerCore_;
        uint32_t tileBytes = GN0 * GK0 * sizeof(WeightT);
        uint32_t srcGmOff = n1Start * GN0 * GK0;
        uint16_t blkLen = static_cast<uint16_t>((n1PerCore_ * tileBytes) / 32);
        uint16_t srcGap = static_cast<uint16_t>(((n1Total_ - n1PerCore_) * tileBytes) / 32);
        DataCopyParams cp(static_cast<uint16_t>(k1Total_), blkLen, srcGap, 0);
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

// Setup the time-invariant part of Load3D (stride, kernel, dilation, cin).
template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernel<Mode>::SetupLoad3DInvariant()
{
    const auto& ri = tiling_->runInfo;

    Load3DSetPaddingCal(0);

    load3dXtBase_ = ((static_cast<uint64_t>(ri.strideW) & MASK_6) << 0) |
                    ((static_cast<uint64_t>(ri.kw) & MASK_8) << KERNELW_OFFSET) |
                    ((static_cast<uint64_t>(ri.kh) & MASK_8) << KERNELH_OFFSET) |
                    ((static_cast<uint64_t>(ri.strideH) & MASK_6) << STRIDEH_OFFSET) |
                    ((static_cast<uint64_t>(ri.kw) & NINTH_BIT_MASK) << KERNELW_HIGHEST_BIT_OFFSET) |
                    ((static_cast<uint64_t>(ri.kh) & NINTH_BIT_MASK) << KERNELH_HIGHEST_BIT_OFFSET) |
                    ((static_cast<uint64_t>(ri.dilationW) & MASK_8) << DILATIONW_OFFSET) |
                    ((static_cast<uint64_t>(ri.dilationH) & MASK_8) << DILATIONH_OFFSET) |
                    ((static_cast<uint64_t>(cinAligned_) & MASK_16) << CIN_OFFSET);
}

// Setup the per-chunk part of Load3D (hiL1, wiL1, pad and position).
template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernel<Mode>::SetupLoad3DForChunk(
    uint32_t curHi, uint32_t mOff, uint32_t curM,
    uint32_t padTop, uint32_t padBottom)
{
    const auto& ri = tiling_->runInfo;
    const auto& at = tiling_->apiTiling;

    uint8_t padList[4] = {
        static_cast<uint8_t>(at.padLeft),
        static_cast<uint8_t>(at.padRight),
        static_cast<uint8_t>(padTop),
        static_cast<uint8_t>(255)
    };
    Load3DSetFMatrixCal(curHi, orgWin_, padList);

    // Update load3dXmTmp_ for this chunk (posM depends on mOff).
    uint32_t curMAlign = GAlignUp(curM, GM0);
    // posM must be relative to the chunk's first output row, since
    // the L1 buffer contains only the chunk's portion of the FMAP.
    uint32_t firstOutRow = (mIdxStart_ + mOff) / orgWo_;
    uint32_t firstOutCol = (mIdxStart_ + mOff) % orgWo_;
    uint32_t posM = firstOutCol;

    load3dXmTmp_ = ((static_cast<uint64_t>(curMAlign) & MASK_16) << MSTEP_OFFSET) |
                    ((static_cast<uint64_t>(posM)      & MASK_16) << POSM_OFFSET);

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
    param.SetConfig1(load3dXtBase_);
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

    // ---- Stage 1: Load weight, bias, scale once (pipeline ID 0) ----
    LoadWeightL1();
    LoadBiasScaleL1();
    SetFlag<HardEvent::MTE2_MTE1>(EVT_WBS_DONE);
    WaitFlag<HardEvent::MTE2_MTE1>(EVT_WBS_DONE);

    // ---- Stage 2: Setup time-invariant Load3D ----
    SetupLoad3DInvariant();

    uint32_t kL0 = at.kL0;
    uint32_t kL0Iters = GCeilDiv(kTotal_, kL0);
    LocalTensor<WeightT> bl1(TPosition::B1, bl1OffBytes_, bl1ElemCount_);

    // ---- Stage 3: M-loop with L1 double buffering ----
    // Each M-chunk (hoL0_ output positions) gets its own FMAP loaded into
    // one of two L1 buffers.  While the current buffer feeds the L0 K-loop,
    // the next chunk is pre-loaded into the other buffer.
    //
    // Pipeline IDs:
    //   0 → weight / bias / scale (already loaded above)
    //   1 → FMAP L1 buffer 0
    //   2 → FMAP L1 buffer 1

    uint32_t buf = 0;
    event_t   ev  = EVT_FMAP_BUF0;
    bool firstChunk = true;

    for (uint32_t mOff = 0; mOff < actualM_; mOff += hoL0_) {
        uint32_t curM = hoL0_;
        if (mOff + curM > actualM_) curM = actualM_ - mOff;

        // Compute per-chunk FMAP parameters.
        uint32_t curHi, padTop, padBottom, hiLoadOff;
        CalcChunkFmap(mOff, curM, curHi, padTop, padBottom, hiLoadOff);

        if (firstChunk) {
            // Pre-load the very first chunk (no overlap yet).
            LoadFmapL1Chunk(buf, curHi, hiLoadOff, padTop, padBottom);
            SetFlag<HardEvent::MTE2_MTE1>(ev);
            firstChunk = false;
        }

        // Wait for current FMAP buffer to be ready.
        WaitFlag<HardEvent::MTE2_MTE1>(ev);

        // Pre-load the next chunk into the other buffer (if one exists).
        uint32_t nextMOff = mOff + curM;
        if (nextMOff < actualM_) {
            uint32_t nextM = hoL0_;
            if (nextMOff + nextM > actualM_) nextM = actualM_ - nextMOff;
            uint32_t nextHi, nextPadTop, nextPadBot, nextHiLoadOff;
            CalcChunkFmap(nextMOff, nextM, nextHi, nextPadTop, nextPadBot, nextHiLoadOff);

            uint32_t nextBuf = 1 - buf;
            event_t   nextEv = (nextBuf == 0) ? EVT_FMAP_BUF0 : EVT_FMAP_BUF1;
            LoadFmapL1Chunk(nextBuf, nextHi, nextHiLoadOff, nextPadTop, nextPadBot);
            SetFlag<HardEvent::MTE2_MTE1>(nextEv);
        }

        // Setup Load3D for this chunk.
        SetupLoad3DForChunk(curHi, mOff, curM, padTop, padBottom);

        // Point al1 to the current L1 FMAP buffer.
        uint32_t al1ElemCount = curHi * orgWin_ * cinAligned_;
        uint32_t al1BufOff    = buf * al1BufBytes_;
        LocalTensor<InputT> al1(TPosition::A1, al1BufOff, al1ElemCount);

        // ---- Inner K-loop with L0 ping-pong (unchanged) ----
        uint32_t curMAlign = GAlignUp(curM, GM0);
        LocalTensor<AccumT> cl0(TPosition::CO1, 0, L0C_ELEMS);

        MmadParams mp;
        mp.m = curMAlign;
        mp.n = singleCoreCo_;
        mp.k = kL0;
        bool firstMmad = true;

        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));

        for (uint32_t kl0 = 0; kl0 < kL0Iters; kl0++) {
            uint32_t kOff = kl0 * kL0;
            uint32_t lbuf = kl0 % 2;
            event_t lev = static_cast<event_t>(lbuf);

            LocalTensor<InputT>  al0(TPosition::A2, lbuf * AL0_BUF_BYTES, AL0_BUF_ELEMS);
            LocalTensor<WeightT> bl0(TPosition::B2, lbuf * BL0_BUF_BYTES, BL0_BUF_ELEMS);

            WaitFlag<HardEvent::M_MTE1>(lev);

            if (mOff == 0 && kl0 == 0 && tiling_->runInfo.hasBias) {
                LoadBiasToBT();
            }

            DoLoadAL0(al1, al0, kOff, kL0);
            DoLoadBL0(bl0, bl1, kOff, kL0);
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

            mp.unitFlag = (kl0 == kL0Iters - 1) ? UNIT_FLAG_FINAL_ACCUM
                                                : UNIT_FLAG_NO_FINAL_ACCUM;

            Mmad(cl0, al0, bl0, mp);
            SetFlag<HardEvent::M_MTE1>(lev);
        }

        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));

        SetFlag<HardEvent::M_FIX>(EVT_CUBE_FIX);
        WaitFlag<HardEvent::M_FIX>(EVT_CUBE_FIX);

        DoCopyOut(cl0, mOff, curM, curMAlign, actualCo_);

        // Advance to next buffer.
        buf = 1 - buf;
        ev  = (buf == 0) ? EVT_FMAP_BUF0 : EVT_FMAP_BUF1;
    }
}

// Backward-compatible aliases
using Conv2dSmallKernelInt8 = Conv2dSmallKernel<Conv2dMode::INT8_TO_FP16>;
using Conv2dSmallKernelFp16 = Conv2dSmallKernel<Conv2dMode::FP16_TO_FP16>;

#endif
