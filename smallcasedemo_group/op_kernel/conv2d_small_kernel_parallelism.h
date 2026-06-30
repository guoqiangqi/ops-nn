// Conv2D with L1 cin-splitting pipeline for Atlas A5 (DAV-3510).
// Inherits Conv2dSmallKernel and replaces fullload with ping-pong
// double-buffered cin chunk loading, enabling larger models that
// would not fit in a single L1 fullload.
//
// When to use:
//   - Large cin where fullload fmap exceeds ~half of L1 (256KB)
//   - cinAligned_ >= 2 * GK0 (at minimum; 4 * GK0 preferred)
//   - Non-1x1 kernels benefit more from split (less weight reload)
//
// Group convolution is fully supported via inherited base-class
// group addressing (groupIdx_, fmapGm_, filterGm_, etc.).

#ifndef CONV2D_SMALL_KERNEL_PARALLELISM_H
#define CONV2D_SMALL_KERNEL_PARALLELISM_H

#include "conv2d_kernel.h"

using namespace AscendC;

template <Conv2dMode Mode>
class Conv2dSmallKernelParallelism : public Conv2dSmallKernel<Mode> {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR filter, GM_ADDR bias,
                                GM_ADDR scale, GM_ADDR y, const Conv2DTilingData* tiling);
    __aicore__ inline void Process();

private:
    using Base = Conv2dSmallKernel<Mode>;
    using typename Base::InputT;
    using typename Base::WeightT;
    using typename Base::BiasT;
    using typename Base::AccumT;
    using typename Base::OutputT;
    using typename Base::ScaleT;
    using Base::GK0;
    using Base::AL0_BUF_BYTES;
    using Base::BL0_BUF_BYTES;
    using Base::AL0_BUF_ELEMS;
    using Base::BL0_BUF_ELEMS;
    using Base::L0C_ELEMS;

    __aicore__ inline void CalcChunkFmap(uint32_t mOff, uint32_t curM,
                                          uint32_t& curHi, uint32_t& padTop,
                                          uint32_t& padBottom, uint32_t& hiLoadOff);
    __aicore__ inline void LoadFmapL1Chunk(uint32_t bufIdx, uint32_t curHi,
                                            uint32_t hiLoadOff, uint32_t padTop,
                                            uint32_t padBottom, uint32_t cinOff,
                                            uint32_t curCin);
    __aicore__ inline void LoadWeightL1Block(uint32_t kOff, uint32_t curK);
    __aicore__ inline void SetupLoad3DForChunk(uint32_t curHi, uint32_t mOff,
                                                uint32_t curM, uint32_t padTop,
                                                uint32_t padBottom);

    bool useL1Split_;
    uint32_t cinL1_;
    uint32_t cinL1Blocks_;
    uint32_t al1BufBytes_;
    uint32_t al1ElemPerBuf_;
    uint32_t n1TotalWeight_;  // N1 total for weight GM addressing (per-group)
};

// ======== Init: base + L1 split detection ========
template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernelParallelism<Mode>::Init(
    GM_ADDR x, GM_ADDR filter, GM_ADDR bias,
    GM_ADDR scale, GM_ADDR y, const Conv2DTilingData* tiling)
{
    // Base init: block decomposition, group addressing, fullload L1 layout
    Base::Init(x, filter, bias, scale, y, tiling);
    if (!this->coreActive_) return;

    // Per-group cout total N1 (for weight block GM addressing)
    uint32_t groupCoutPar = this->tiling_->cout / this->tiling_->groups;
    uint32_t groupsPerCorePar = this->tiling_->groups / this->tiling_->groupDim;
    uint32_t coutAlignedPar = GAlignUp(groupsPerCorePar * groupCoutPar, GN0);
    n1TotalWeight_ = coutAlignedPar / GN0;

    // Split detection
    useL1Split_ = false;
    cinL1_ = this->cinAligned_;
    cinL1Blocks_ = 1;
    al1BufBytes_ = 0;
    al1ElemPerBuf_ = 0;

    uint32_t kernelHxW = static_cast<uint32_t>(this->tiling_->kh) * static_cast<uint32_t>(this->tiling_->kw);
    if (kernelHxW == 1) {
        if (this->cinAligned_ >= CIN_L1_SPLIT_QUARTER * MIN_GK0_MULTIPLIER_PER_SPLIT_1X1 * GK0) {
            cinL1_ = GAlignUp(this->cinAligned_ / CIN_L1_SPLIT_QUARTER, GK0);
        } else if (this->cinAligned_ >= CIN_L1_SPLIT_HALF * MIN_GK0_MULTIPLIER_PER_SPLIT_1X1 * GK0) {
            cinL1_ = GAlignUp(this->cinAligned_ / CIN_L1_SPLIT_HALF, GK0);
        }
    } else {
        if (this->cinAligned_ >= CIN_L1_SPLIT_QUARTER * GK0) {
            cinL1_ = GAlignUp(this->cinAligned_ / CIN_L1_SPLIT_QUARTER, GK0);
        } else if (this->cinAligned_ >= CIN_L1_SPLIT_HALF * GK0) {
            cinL1_ = GAlignUp(this->cinAligned_ / CIN_L1_SPLIT_HALF, GK0);
        }
    }

    cinL1Blocks_ = GCeilDiv(this->cinAligned_, cinL1_);
    if (cinL1Blocks_ > 1) {
        useL1Split_ = true;

        // Max Hi for one hoL0 chunk (buffer sizing)
        uint32_t maxHoRelEnd = (this->hoL0_ + static_cast<uint32_t>(this->tiling_->wout) - 2) /
                               static_cast<uint32_t>(this->tiling_->wout);
        uint32_t maxHiL1 = maxHoRelEnd * static_cast<uint32_t>(this->tiling_->strideH) +
                           static_cast<uint32_t>(this->tiling_->dilationH) *
                           (static_cast<uint32_t>(this->tiling_->kh) - 1) +
                           static_cast<uint32_t>(this->tiling_->padTop) + 1;
        uint32_t hinFull = static_cast<uint32_t>(this->tiling_->hin) +
                           static_cast<uint32_t>(this->tiling_->padTop) +
                           static_cast<uint32_t>(this->tiling_->padBottom);
        if (maxHiL1 > hinFull) maxHiL1 = hinFull;

        al1ElemPerBuf_ = maxHiL1 * this->orgWin_ * cinL1_;
        al1BufBytes_   = al1ElemPerBuf_ * sizeof(InputT);

        // Recompute L1 layout: A1: [fmap_buf0 | fmap_buf1]  B1: [weight]  A1: [bias | scale]
        this->bl1OffBytes_  = 2 * al1BufBytes_;
        this->bl1ElemCount_ = this->k1Total_ * this->n1PerCore_ * GN0 * GK0;
        uint32_t afterBl1Split = this->bl1OffBytes_ + this->bl1ElemCount_ * sizeof(WeightT);
        this->biasL1OffBytes_ = GAlignUp(afterBl1Split, 32);

        if constexpr (Base::Traits::hasScale) {
            uint32_t afterBiasSplit = this->biasL1OffBytes_ + this->singleCoreCo_ * sizeof(BiasT);
            this->scaleL1OffBytes_ = GAlignUp(afterBiasSplit, 32);
        }
    }
}

// ======== CalcChunkFmap: compute H range for an M chunk ========
template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernelParallelism<Mode>::CalcChunkFmap(
    uint32_t mOff, uint32_t curM,
    uint32_t& curHi, uint32_t& padTop,
    uint32_t& padBottom, uint32_t& hiLoadOff)
{
    uint32_t hoStart = (this->mIdxStart_ + mOff) / static_cast<uint32_t>(this->tiling_->wout);
    uint32_t hoEnd   = (this->mIdxStart_ + mOff + curM - 1) / static_cast<uint32_t>(this->tiling_->wout);
    uint32_t hoRelEnd = hoEnd - hoStart;

    uint32_t hiStart = hoStart * static_cast<uint32_t>(this->tiling_->strideH);
    uint32_t hiEnd   = hoEnd * static_cast<uint32_t>(this->tiling_->strideH) +
                        static_cast<uint32_t>(this->tiling_->dilationH) *
                        (static_cast<uint32_t>(this->tiling_->kh) - 1);
    uint32_t hinVal  = static_cast<uint32_t>(this->tiling_->hin);

    if (hiStart < static_cast<uint32_t>(this->tiling_->padTop)) {
        padTop    = static_cast<uint32_t>(this->tiling_->padTop) - hiStart;
        hiLoadOff = 0;
    } else {
        padTop    = 0;
        hiLoadOff = hiStart - static_cast<uint32_t>(this->tiling_->padTop);
    }

    uint32_t needHi = hoRelEnd * static_cast<uint32_t>(this->tiling_->strideH) +
        static_cast<uint32_t>(this->tiling_->dilationH) *
        (static_cast<uint32_t>(this->tiling_->kh) - 1) + padTop + 1;
    uint32_t maxGmRows = hinVal - hiLoadOff;
    curHi = (needHi < maxGmRows) ? needHi : maxGmRows;
    padBottom = 0;
}

// ======== Load one cin chunk of fmap into ping-pong buffer ========
template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernelParallelism<Mode>::LoadFmapL1Chunk(
    uint32_t bufIdx, uint32_t curHi, uint32_t hiLoadOff,
    uint32_t padTop, uint32_t padBottom, uint32_t cinOff, uint32_t curCin)
{
    uint32_t elemCount = curHi * this->orgWin_ * curCin;
    uint32_t bufByteOff = bufIdx * al1BufBytes_;
    LocalTensor<InputT> al1(TPosition::A1, bufByteOff, elemCount);

    Dn2NzParams p;
    p.dnNum = 1;
    p.nValue = curHi * this->orgWin_;
    p.dValue = curCin;
    p.srcDnMatrixStride = 0;
    p.srcDValue = static_cast<uint32_t>(this->tiling_->hin * this->tiling_->win);
    p.dstNzC0Stride = curHi * this->orgWin_;
    p.dstNzNStride = 1;
    p.dstNzMatrixStride = 0;

    uint64_t gmOff = static_cast<uint64_t>(cinOff) * static_cast<uint64_t>(this->tiling_->hin) *
        static_cast<uint64_t>(this->tiling_->win) +
        static_cast<uint64_t>(hiLoadOff) * this->orgWin_;
    DataCopy(al1, this->fmapGm_[gmOff], p);
}

// ======== Load weight block for current cin range ========
template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernelParallelism<Mode>::LoadWeightL1Block(
    uint32_t kOff, uint32_t curK)
{
    uint32_t k1Block = GCeilDiv(curK, GK0);
    uint32_t k1Start = kOff / GK0;
    uint32_t elemCount = k1Block * this->n1PerCore_ * GN0 * GK0;

    uint32_t l1ByteOff = this->bl1OffBytes_ +
        k1Start * this->n1PerCore_ * GN0 * GK0 * sizeof(WeightT);
    LocalTensor<WeightT> bl1(TPosition::B1, l1ByteOff, elemCount);

    if (this->tiling_->nDim == 1) {
        uint32_t gmOff = k1Start * n1TotalWeight_ * GN0 * GK0;
        DataCopy(bl1, this->filterGm_[gmOff], elemCount);
    } else {
        uint32_t n1Start = this->nIdx_ * this->singleCoreCo_ / GN0;
        uint32_t tileBytes = GN0 * GK0 * sizeof(WeightT);
        uint32_t srcGmOff = k1Start * n1TotalWeight_ * GN0 * GK0 + n1Start * GN0 * GK0;
        uint16_t blkLen = static_cast<uint16_t>((this->n1PerCore_ * tileBytes) / 32);
        uint16_t srcGap = static_cast<uint16_t>(((n1TotalWeight_ - this->n1PerCore_) * tileBytes) / 32);
        DataCopyParams cp(static_cast<uint16_t>(k1Block), blkLen, srcGap, 0);
        DataCopy(bl1, this->filterGm_[srcGmOff], cp);
    }
}

// ======== Setup Load3D for current chunk (cinL1_ instead of cinAligned_) ========
template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernelParallelism<Mode>::SetupLoad3DForChunk(
    uint32_t curHi, uint32_t mOff, uint32_t curM,
    uint32_t padTop, uint32_t padBottom)
{
    uint8_t padList[4] = {
        static_cast<uint8_t>(this->tiling_->padLeft),
        static_cast<uint8_t>(this->tiling_->padRight),
        static_cast<uint8_t>(padTop),
        255  // PAD_BOTTOM_VALUE
    };
    Load3DSetFMatrixCal(curHi, this->orgWin_, padList);
    Load3DSetPaddingCal(0);

    uint32_t curMAlign = GAlignUp(curM, GM0);
    uint32_t firstOutCol = (this->mIdxStart_ + mOff) % static_cast<uint32_t>(this->tiling_->wout);

    this->load3dXmTmp_ = ((static_cast<uint64_t>(curMAlign) & MASK_16) << MSTEP_OFFSET) |
                          ((static_cast<uint64_t>(firstOutCol) & MASK_16) << POSM_OFFSET);

    this->load3dXtBase_ = ((static_cast<uint64_t>(this->tiling_->strideW) & MASK_6) << 0) |
                           ((static_cast<uint64_t>(this->tiling_->kw) & MASK_8) << KERNELW_OFFSET) |
                           ((static_cast<uint64_t>(this->tiling_->kh) & MASK_8) << KERNELH_OFFSET) |
                           ((static_cast<uint64_t>(this->tiling_->strideH) & MASK_6) << STRIDEH_OFFSET) |
                           ((static_cast<uint64_t>(this->tiling_->kw) & NINTH_BIT_MASK) << KERNELW_HIGHEST_BIT_OFFSET) |
                           ((static_cast<uint64_t>(this->tiling_->kh) & NINTH_BIT_MASK) << KERNELH_HIGHEST_BIT_OFFSET) |
                           ((static_cast<uint64_t>(this->tiling_->dilationW) & MASK_8) << DILATIONW_OFFSET) |
                           ((static_cast<uint64_t>(this->tiling_->dilationH) & MASK_8) << DILATIONH_OFFSET) |
                           ((static_cast<uint64_t>(cinL1_) & MASK_16) << CIN_OFFSET);

    SetLoadDataRepeatWithStride(
        LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(curMAlign / GM0)));
}

// ======== L1 Split Process ========
template <Conv2dMode Mode>
__aicore__ inline void Conv2dSmallKernelParallelism<Mode>::Process()
{
    if (!this->coreActive_ || this->actualCo_ == 0) return;

    if (!useL1Split_) {
        // Fallback: delegate to base fullload
        Base::Process();
        return;
    }

    // ---- L1 split pipeline ----
    this->LoadBiasScaleL1();
    SetFlag<HardEvent::MTE2_MTE1>(EVT_WBS_DONE);
    WaitFlag<HardEvent::MTE2_MTE1>(EVT_WBS_DONE);

    uint32_t kL0 = this->tiling_->kL0;
    uint32_t kL0Iters = GCeilDiv(this->kTotal_, kL0);
    uint32_t kernelHxW = static_cast<uint32_t>(this->tiling_->kh) * static_cast<uint32_t>(this->tiling_->kw);

    LocalTensor<WeightT> bl1Full(TPosition::B1, this->bl1OffBytes_, this->bl1ElemCount_);

    if (this->tiling_->hasBias) {
        this->LoadBiasToBT();
    }

    for (uint32_t mOff = 0; mOff < this->actualM_; mOff += this->hoL0_) {
        uint32_t curM = this->hoL0_;
        if (mOff + curM > this->actualM_) curM = this->actualM_ - mOff;

        uint32_t curHi, padTop, padBottom, hiLoadOff;
        CalcChunkFmap(mOff, curM, curHi, padTop, padBottom, hiLoadOff);

        uint32_t curMAlign = GAlignUp(curM, GM0);
        LocalTensor<AccumT> cl0(TPosition::CO1, 0, L0C_ELEMS);

        MmadParams mp;
        mp.m = curMAlign;
        mp.n = this->singleCoreCo_;
        bool firstMmad = true;

        SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
        SetFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);

        for (uint32_t kl1 = 0; kl1 < cinL1Blocks_; kl1++) {
            uint32_t cinOff = kl1 * cinL1_;
            uint32_t curCinOri = cinL1_;
            uint32_t curCin = cinL1_;

            if (cinOff + curCin > this->cinAligned_) {
                curCin = this->cinAligned_ - cinOff;
                curCinOri = this->tiling_->singleCoreCi - cinOff;
            }

            uint32_t kOff = cinOff * kernelHxW;
            uint32_t curKL1 = curCin * kernelHxW;

            uint32_t kl1Buf = kl1 % 2;
            event_t  kl1Ev = (kl1Buf == 0) ? EVT_FMAP_BUF0 : EVT_FMAP_BUF1;

            WaitFlag<HardEvent::MTE1_MTE2>(kl1Ev);

            LoadFmapL1Chunk(kl1Buf, curHi, hiLoadOff, padTop, padBottom, cinOff, curCinOri);
            if (mOff == 0) {
                LoadWeightL1Block(kOff, curKL1);
            }

            SetFlag<HardEvent::MTE2_MTE1>(kl1Ev);
            WaitFlag<HardEvent::MTE2_MTE1>(kl1Ev);

            SetupLoad3DForChunk(curHi, mOff, curM, padTop, padBottom);

            uint32_t al1ElemCount = curHi * this->orgWin_ * curCin;
            uint32_t al1BufOff    = kl1Buf * al1BufBytes_;
            LocalTensor<InputT> al1(TPosition::A1, al1BufOff, al1ElemCount);

            uint32_t kl0Start = kOff / kL0;
            uint32_t kl0End   = GCeilDiv(kOff + curKL1, kL0);
            if (kl0End > kL0Iters) kl0End = kL0Iters;

            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));

            for (uint32_t kl0 = kl0Start; kl0 < kl0End; kl0++) {
                uint32_t kOffInner = kl0 * kL0;
                uint32_t curKInner = kL0;
                if (kOffInner + curKInner > kOff + curKL1) curKInner = kOff + curKL1 - kOffInner;

                uint32_t lbuf = kl0 % 2;
                event_t lev = static_cast<event_t>(lbuf);

                LocalTensor<InputT>  al0(TPosition::A2, lbuf * AL0_BUF_BYTES, AL0_BUF_ELEMS);
                LocalTensor<WeightT> bl0(TPosition::B2, lbuf * BL0_BUF_BYTES, BL0_BUF_ELEMS);

                WaitFlag<HardEvent::M_MTE1>(lev);

                this->DoLoadAL0(al1, al0, kOffInner - kOff, curKInner);
                this->DoLoadBL0(bl0, bl1Full, kOffInner, curKInner);
                SetFlag<HardEvent::MTE1_M>(lev);
                WaitFlag<HardEvent::MTE1_M>(lev);

                if (firstMmad) {
                    mp.cmatrixInitVal = !(this->tiling_->hasBias);
                    mp.cmatrixSource  = (this->tiling_->hasBias != 0);
                    firstMmad = false;
                } else {
                    mp.cmatrixInitVal = false;
                    mp.cmatrixSource  = false;
                }

                bool isLast = (kl1 == cinL1Blocks_ - 1) && (kl0 == kl0End - 1);
                mp.unitFlag = isLast ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                mp.k = curKInner;

                Mmad(cl0, al0, bl0, mp);
                SetFlag<HardEvent::M_MTE1>(lev);
            }

            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));

            SetFlag<HardEvent::MTE1_MTE2>(kl1Ev);
        }

        WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_FMAP_BUF1);

        this->DoCopyOut0(cl0, mOff, curM, curMAlign, this->actualCo_, UNIT_FLAG_ENABLE_WITH_FLIP);
    }
}

// Backward-compatible aliases
using Conv2dSmallKernelParallelismInt8 = Conv2dSmallKernelParallelism<Conv2dMode::INT8_TO_FP16>;
using Conv2dSmallKernelParallelismFp16 = Conv2dSmallKernelParallelism<Conv2dMode::FP16_TO_FP16>;

#endif
