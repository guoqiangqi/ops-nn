/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may refer to the License in the root of the software repository for the full text of the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV2D_ONLY_L0B_MCHUNK_H
#define CONV2D_ONLY_L0B_MCHUNK_H

#include "conv2d_only_l0b.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)

// ---------------------------------------------------------------------------
// only_l0b M-chunk pipeline: A/B variant of Conv2dOnlyL0b (see
// docs/Conv2dOnlyL0bMChunkPipeline5162.md).
//
// "fmap GM->L1 plays the role of L0A": A1 holds ONE chunk window (one CO1
// tile's input extent) double-buffered; weight stays fully resident in B1.
// Loop order flips to M-chunk outer x N-tile inner so each fetched window is
// reused by every N tile; the next chunk's window is prefetched from GM while
// the current chunk computes (the only DDR traffic in steady state, overlapped
// with compute plus the fixpipe output writes).
//
// Selection: runtime switch on tilingData.iterateMNOrder
// (CONV_ITER_ORDER_MITER_FIRST -> this template, NITER_FIRST -> full-load
// template). Post-PR the host thin layer sets it per the G1-G4 guards.
//
// Shared, already-audited mechanics are transcribed from conv2d_only_l0b.h:
// weight/bias L1 loads + MTE2_MTE1 gate, B2 slab/pingpong supply, ConvFix
// accumulation with CO1 half pingpong, BT lifecycle, fixpipe NCHW params.
// New here: per-chunk window math (arch35 ComputeHiPadRange style, window
// row 0 == the chunk's first needed virtual input row, so StepPos starts at
// 0), A1 double-buffer choreography, per-chunk fmatrix/kernel configs.
// ---------------------------------------------------------------------------

// Event ids (per HardEvent pair):
//   MTE2_M / M_MTE2 : 0/1 = A1 double-buffer halves (chunk-level prefetch)
//   M_MTE1 / MTE1_M : 0/1 = B2 pingpong halves (or slab lifecycle), 2 = BT
//   MTE2_MTE1       : 0 = weight+bias landed gate (MTE1 queue head)
//   M_FIX / FIX_M   : 0/1 = CO1 pingpong halves
constexpr event_t OL0B_MC_EVT_A1_BASE = static_cast<event_t>(0);

template <typename FmapT, typename WeightT, typename BiasT, typename OutT, bool IsNHWCin>
class Conv2dOnlyL0bMChunk {
public:
    using L0cT = int32_t; // 5162 cube result is fixed int32

    __aicore__ inline Conv2dOnlyL0bMChunk() = default;

    __aicore__ inline void Init(const Conv2DTilingData& tiling)
    {
        tiling_ = &tiling;
        InitDims();
        InitChunkGrid();
        InitL1Layout();
        InitGlobalConfigs();
    }

    __aicore__ inline void Process(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
                                   const ExtendParams* extendParams = nullptr)
    {
        InitQuantRelu(extendParams);
        if (extendParams != nullptr &&
            (tiling_->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT) ||
             tiling_->reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU))) {
            SetFlag<HardEvent::FIX_MTE1>(OL0B_EVT_FB); // prime: FB free for the first tile
        }
        LoadWeightBiasL1(filter, bias);
        // MTE2 -> MTE1 gate at the MTE1 queue head: B1/bias landed before any
        // L1->B2/BT copy. Set once: B1 never reloads.
        SetFlag<HardEvent::MTE2_MTE1>(OL0B_EVT_L1_MTE1);
        WaitFlag<HardEvent::MTE2_MTE1>(OL0B_EVT_L1_MTE1);

        const uint32_t total = batch_ * hChunks_ * wChunks_;
        LoadFmapChunk(x, 0, 0); // chunk 0 -> buffer 0
        SetFlag<HardEvent::MTE2_M>(OL0B_MC_EVT_A1_BASE);
        for (uint32_t i = 0; i < total; i++) {
            const uint32_t buf = i & 1;
            const event_t aEv = static_cast<event_t>(OL0B_MC_EVT_A1_BASE + buf);
            WaitFlag<HardEvent::MTE2_M>(aEv); // chunk i window landed (enqueued on M)
            if (i + 1 < total) {
                // Prefetch chunk i+1 into the other buffer; MTE2 waits until M
                // drained chunk i-1's ConvFixes (its release), then the GM load
                // overlaps chunk i's compute.
                WaitFlag<HardEvent::M_MTE2>(
                    static_cast<event_t>(OL0B_MC_EVT_A1_BASE + (buf ^ 1)));
                LoadFmapChunk(x, i + 1, buf ^ 1);
                SetFlag<HardEvent::MTE2_M>(static_cast<event_t>(OL0B_MC_EVT_A1_BASE + (buf ^ 1)));
            }
            ComputeChunk(y, i, buf);
            SetFlag<HardEvent::M_MTE2>(aEv); // release chunk i's buffer
        }
    }

protected:
    struct ChunkWin {
        uint32_t hiLoad;
        uint32_t wiLoad;
        uint32_t padTop;
        uint32_t padBottom;
        uint32_t padLeft;
        uint32_t padRight;
        uint32_t hiStart; // GM row/col of the window's first loaded element
        uint32_t wiStart;
    };

    // ---------------- Init ----------------
    __aicore__ inline void InitDims()
    {
        cin_ = static_cast<uint32_t>(tiling_->orgCi);
        co_ = static_cast<uint32_t>(tiling_->orgCo);
        k0_ = C0_SIZE / sizeof(WeightT);
        cinAlign_ = static_cast<uint32_t>(AlignB(cin_, k0_));
        coAlign_ = static_cast<uint32_t>(AlignB(co_, OL0B_N0));
        khkw_ = tiling_->kernelHxkernelW;
        kTotalAlign_ = cinAlign_ * khkw_;
        kL0_ = k0_ * khkw_;
        kIters_ = kTotalAlign_ / kL0_;
        cinTailBlk_ = cin_ % k0_;
        cinTailBlk_ = cinTailBlk_ == 0 ? k0_ : cinTailBlk_;
        nL0_ = tiling_->nL0;
        hoL0_ = tiling_->hoL0; // chunk height: one CO1 tile's output extent
        woL0_ = tiling_->woL0; // chunk width
        ho_ = static_cast<uint32_t>(tiling_->singleCoreHo);
        wo_ = static_cast<uint32_t>(tiling_->singleCoreWo);
        batch_ = tiling_->batch;
        hChunks_ = static_cast<uint32_t>(CeilDiv(ho_, hoL0_));
        wChunks_ = static_cast<uint32_t>(CeilDiv(wo_, woL0_));
        hoTail_ = ho_ % hoL0_;
        hoTail_ = hoTail_ == 0 ? hoL0_ : hoTail_;
        woTail_ = wo_ % woL0_;
        woTail_ = woTail_ == 0 ? woL0_ : woTail_;
        coBlocks_ = coAlign_ / OL0B_N0;
        b2ChunkBlks_ = kL0_ / k0_;
        dilKH_ = 1 + (tiling_->kernelH - 1) * tiling_->dilationH;
        dilKW_ = 1 + (tiling_->kernelW - 1) * tiling_->dilationW;
    }

    // Per-chunk window: output rows [h0, h0+curHo) need virtual input rows
    // [h0*sH - padT, (h0+curHo-1)*sH - padT + dilKH). Window row 0 == the
    // chunk's first needed virtual row, so StepPos always starts at 0.
    __aicore__ inline void CalcChunkWindow(ChunkWin& w, uint32_t hi, uint32_t wi) const
    {
        const uint32_t curHo = (hi == hChunks_ - 1) ? hoTail_ : hoL0_;
        const uint32_t curWo = (wi == wChunks_ - 1) ? woTail_ : woL0_;
        const int32_t h0 = static_cast<int32_t>(hi * hoL0_);
        const int32_t w0 = static_cast<int32_t>(wi * woL0_);
        const int32_t hLo = h0 * tiling_->strideH - static_cast<int32_t>(tiling_->padTop);
        const int32_t hHi = (h0 + curHo - 1) * tiling_->strideH - static_cast<int32_t>(tiling_->padTop) +
                            static_cast<int32_t>(dilKH_);
        const int32_t wLo = w0 * tiling_->strideW - static_cast<int32_t>(tiling_->padLeft);
        const int32_t wHi = (w0 + curWo - 1) * tiling_->strideW - static_cast<int32_t>(tiling_->padLeft) +
                            static_cast<int32_t>(dilKW_);
        const int32_t orgHi = static_cast<int32_t>(tiling_->orgHi);
        const int32_t orgWi = static_cast<int32_t>(tiling_->orgWi);
        const int32_t hStart = hLo > 0 ? hLo : 0;
        const int32_t hLast = hHi - 1 < orgHi - 1 ? hHi - 1 : orgHi - 1;
        const int32_t wStart = wLo > 0 ? wLo : 0;
        const int32_t wLast = wHi - 1 < orgWi - 1 ? wHi - 1 : orgWi - 1;
        w.hiStart = static_cast<uint32_t>(hStart);
        w.wiStart = static_cast<uint32_t>(wStart);
        w.hiLoad = static_cast<uint32_t>(hLast - hStart + 1);
        w.wiLoad = static_cast<uint32_t>(wLast - wStart + 1);
        w.padTop = static_cast<uint32_t>(hStart - hLo);
        w.padBottom = static_cast<uint32_t>(hHi - 1 - hLast);
        w.padLeft = static_cast<uint32_t>(wStart - wLo);
        w.padRight = static_cast<uint32_t>(wHi - 1 - wLast);
        ascendc_assert((w.hiLoad > 0 && w.wiLoad > 0), "only_l0b_mc: degenerate chunk window (pad >= kernel?)");
    }

    __aicore__ inline void InitChunkGrid()
    {
        // Max window over all chunks sizes the A1 buffers (edge chunks smaller)
        uint32_t maxElems = 0;
        for (uint32_t hi = 0; hi < hChunks_; hi++) {
            for (uint32_t wi = 0; wi < wChunks_; wi++) {
                ChunkWin w;
                CalcChunkWindow(w, hi, wi);
                const uint32_t elems = w.hiLoad * w.wiLoad;
                maxElems = elems > maxElems ? elems : maxElems;
            }
        }
        maxWinElems_ = maxElems;
    }

    __aicore__ inline void InitL1Layout()
    {
        // v1 restriction: chunks are full-width H strips (wChunks == 1). The
        // W-chunk case needs the arch35 "W-window" Nd2Nz/Dn2Nz form whose
        // dstNzC0Stride layout semantics cannot be verified locally; deferred.
        ascendc_assert((wChunks_ == 1), "only_l0b_mc: v1 requires full-width chunks (woL0 >= wo)");
        a1BufBytes_ = static_cast<uint32_t>(AlignB(maxWinElems_ * sizeof(FmapT), ADDR_ALIGN_SIZE));
        bl1Bytes_ = kTotalAlign_ * coAlign_ * sizeof(WeightT);
        biasBytes_ = static_cast<uint32_t>(AlignB(co_ * sizeof(BiasT), ADDR_ALIGN_SIZE));
        const bool vecQuant = tiling_->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT);
        const bool vecRelu = tiling_->reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU);
        scaleBytes_ = vecQuant ? static_cast<uint32_t>(AlignB(co_ * sizeof(uint64_t), ADDR_ALIGN_SIZE)) : 0;
        reluBytes_ = vecRelu ? static_cast<uint32_t>(AlignB(co_ * sizeof(float), ADDR_ALIGN_SIZE)) : 0;
        bl1Off_ = static_cast<uint32_t>(AlignB(2 * a1BufBytes_, ADDR_ALIGN_SIZE));
        biasOff_ = bl1Off_ + static_cast<uint32_t>(AlignB(bl1Bytes_, ADDR_ALIGN_SIZE));
        scaleOff_ = biasOff_ + biasBytes_;
        reluOff_ = scaleOff_ + scaleBytes_;
        const uint32_t used = reluOff_ + reluBytes_;
        ascendc_assert((used <= OL0B_L1_BUDGET), "only_l0b_mc: L1 budget overflow, used=%u", used);
        const uint64_t maxM = AlignB(static_cast<uint64_t>(hoL0_) * woL0_, OL0B_M0);
        ascendc_assert((maxM * AlignB(nL0_, OL0B_N0) * sizeof(L0cT) * 2 <= OL0B_CO1_BYTES),
                       "only_l0b_mc: CO1 capacity overflow");
        slabFullLoad_ = kTotalAlign_ * AlignB(nL0_, OL0B_N0) * sizeof(WeightT) <= OL0B_L0B_BYTES;
    }

    __aicore__ inline void InitGlobalConfigs()
    {
        ConvKernelParams kernelParams;
        kernelParams.SetWStride(tiling_->strideW);
        kernelParams.SetHStride(tiling_->strideH);
        kernelParams.SetWKernel(tiling_->kernelW);
        kernelParams.SetHKernel(tiling_->kernelH);
        kernelParams.SetWDilation(tiling_->dilationW);
        kernelParams.SetHDilation(tiling_->dilationH);
        kernelParams.SetKernelNum(nL0_);
        SetConvKernel(kernelParams);
        FmapT padValue = 0;
        if constexpr (IsSameType<FmapT, int8_t>::value) {
            padValue = static_cast<FmapT>(tiling_->offsetx);
        }
        ConvPaddingBitModeParams<FmapT> paddingParams;
        paddingParams.SetPaddingValue(padValue);
        SetConvPadding(paddingParams);
        SetFixpipePreQuantFlag(OL0B_FLOAT_ONE);
        FixPipeConfigParams fixpParams;
        fixpParams.SetShiftValue(OL0B_SHIFT_VAL);
        fixpParams.SetRestorationCtrl(1);
        SetFixPipeConfig(fixpParams);
        // ReLU/clip/quant mode check is deferred to InitQuantRelu (in Process)
        // where extendParams availability is known: with ExtendConv2D tensors
        // all modes are supported; without, only hardware-only modes.
        // Event priming: B2 halves + BT are free; A1 buffer 1 is free (buffer 0
        // is loaded before the chunk loop and consumed by its own MTE2_M set).
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::M_MTE1>(OL0B_EVT_BT);
        SetFlag<HardEvent::M_MTE2>(static_cast<event_t>(OL0B_MC_EVT_A1_BASE + 1));
    }

    // ---------------- GM -> L1 ----------------
    __aicore__ inline void LoadWeightBiasL1(GM_ADDR filter, GM_ADDR bias)
    {
        GlobalTensor<WeightT> filterGm;
        filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ WeightT*>(filter));
        LocalTensor<WeightT> bl1(TPosition::B1, bl1Off_, bl1Bytes_ / sizeof(WeightT));
        DataCopy<WeightT>(bl1, filterGm[0], bl1Bytes_ / sizeof(WeightT));
        if (tiling_->hasBias != 0) {
            GlobalTensor<BiasT> biasGm;
            biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ BiasT*>(bias));
            LocalTensor<BiasT> biasL1(TPosition::B1, biasOff_, co_);
            DataCopy<BiasT>(biasL1, biasGm[0], co_);
        }
    }

    // Chunk sequence: batch -> hi -> wi (W inner for GM locality). Flattening
    // the batch into the chunk chain lets the prefetch cross batch boundaries
    // with no special casing.
    __aicore__ inline void LoadFmapChunk(GM_ADDR x, uint32_t chunkIdx, uint32_t buf)
    {
        const uint32_t grid = hChunks_ * wChunks_;
        const uint32_t batchIdx = chunkIdx / grid;
        const uint32_t rem = chunkIdx % grid;
        const uint32_t hi = rem / wChunks_;
        const uint32_t wi = rem % wChunks_;
        ChunkWin w;
        CalcChunkWindow(w, hi, wi);
        const uint32_t winElems = w.hiLoad * w.wiLoad;
        LocalTensor<FmapT> al1(TPosition::A1, buf * a1BufBytes_, winElems);
        GlobalTensor<FmapT> fmapGm;
        if constexpr (IsNHWCin) {
            const uint64_t gmOff = static_cast<uint64_t>(batchIdx) * tiling_->hin * tiling_->win * tiling_->cin +
                                   static_cast<uint64_t>(w.hiStart) * tiling_->win * tiling_->cin +
                                   static_cast<uint64_t>(w.wiStart) * tiling_->cin;
            fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x) + gmOff);
            Nd2NzParams p;
            p.ndNum = 1;
            p.nValue = winElems;
            p.dValue = cin_;
            p.srcNdMatrixStride = 0;
            p.srcDValue = static_cast<uint32_t>(tiling_->cin);
            p.dstNzMatrixStride = 0;
            p.dstNzNStride = 1;
            p.dstNzC0Stride = winElems;
            DataCopy<FmapT>(al1, fmapGm[0], p);
        } else {
            const uint64_t gmOff = static_cast<uint64_t>(batchIdx) * tiling_->cin * tiling_->hin * tiling_->win +
                                   static_cast<uint64_t>(w.hiStart) * tiling_->win + w.wiStart;
            fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x) + gmOff);
            Dn2NzParams p;
            p.dnNum = 1;
            p.nValue = winElems;
            p.dValue = cin_;
            p.srcDnMatrixStride = 0;
            p.srcDValue = static_cast<uint32_t>(tiling_->hin * tiling_->win);
            p.dstNzMatrixStride = 0;
            p.dstNzNStride = 1;
            p.dstNzC0Stride = winElems;
            DataCopy<FmapT>(al1, fmapGm[0], p);
        }
    }

    __aicore__ inline void LoadBiasToBT(uint32_t nOff, uint32_t curNAlign)
    {
        WaitFlag<HardEvent::M_MTE1>(OL0B_EVT_BT);
        LocalTensor<L0cT> biasBT(TPosition::C2, 0, coAlign_);
        LocalTensor<BiasT> biasL1(TPosition::B1, biasOff_ + nOff * sizeof(BiasT), curNAlign);
        DataCopyParams btParams(1, static_cast<uint16_t>(curNAlign * sizeof(BiasT) / OL0B_BT_BLOCK), 0, 0);
        DataCopy<L0cT, BiasT>(biasBT, biasL1, btParams);
        SetFlag<HardEvent::MTE1_M>(OL0B_EVT_BT);
    }


    // ---------------- Quant / Relu (ExtendConv2D support) ----------------
    // Transcribed from conv2d_only_l0b.h: identical semantics, see the base
    // template for detailed comments.
    __aicore__ inline void InitQuantRelu(const ExtendParams* ep)
    {
        if (ep == nullptr) {
            // conv2d_v2 (no scale/relu/clip tensors): only hardware-only
            // modes allowed — NORELU(0)/NORMALRELU(1), NO_QUANT(0)
            ascendc_assert((tiling_->reluMode0 <= 1 && tiling_->clipMode0 == 0 && tiling_->quantMode0 == 0),
                           "only_l0b_mc: SCALAR/VECTOR relu, clip, quant need ExtendConv2D tensors");
            return;
        }
        if (tiling_->quantMode0 == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT)) {
            GlobalTensor<uint64_t> scaleGm;
            scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale0));
            SetFixpipePreQuantFlag(scaleGm.GetValue(0));
        }
        if (tiling_->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)) {
            GlobalTensor<uint64_t> scaleGm;
            scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale0));
            LocalTensor<uint64_t> scaleL1(TPosition::B1, scaleOff_, co_);
            DataCopyParams sp(1, static_cast<uint16_t>(co_ * sizeof(uint64_t)), 0, 0);
            DataCopy<uint64_t>(scaleL1, scaleGm[0], co_);
        }
        if (tiling_->reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU)) {
            GlobalTensor<float> reluGm;
            reluGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight0));
            LocalTensor<float> reluL1(TPosition::B1, reluOff_, co_);
            DataCopyParams rp(1, static_cast<uint16_t>(co_ * sizeof(float)), 0, 0);
            DataCopy<float>(reluL1, reluGm[0], co_);
        }
        if (tiling_->reluMode0 == static_cast<uint8_t>(ReluMode::SCALAR_RELU)) {
            GlobalTensor<float> reluGm;
            reluGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight0));
            FixPipeLeakyReluAlphaParams reluAlpha;
            reluAlpha.SetPreValue(static_cast<uint32_t>(reluGm.GetValue(0)));
            SetFixPipeReluAlpha(reluAlpha);
        }
        if (tiling_->clipMode0 == 1) {
            GlobalTensor<uint16_t> clipGm;
            clipGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(ep->clipValue0));
            FixpipeClipReluParams<uint16_t, uint16_t> clipParam;
            clipParam.preValue = clipGm.GetValue(0);
            SetFixPipeClipRelu(clipParam);
        }
    }

    __aicore__ inline void LoadScaleReluFB(uint32_t nOff, uint32_t curNAlign, const ExtendParams* ep)
    {
        if (ep == nullptr) {
            return;
        }
        const bool isVecQuant = tiling_->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT);
        const bool isVecRelu = tiling_->reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU);
        if (!isVecQuant && !isVecRelu) {
            return;
        }
        // FB (ppbuf) is single-buffered: the previous tile's last Fixpipe must
        // have consumed it before this tile overwrites it.
        WaitFlag<HardEvent::FIX_MTE1>(OL0B_EVT_FB);
        FixPipeConfigParams fixpParams;
        fixpParams.SetShiftValue(OL0B_SHIFT_VAL);
        fixpParams.SetRestorationCtrl(1);
        if (isVecQuant) {
            LocalTensor<uint64_t> scaleL1(TPosition::B1, scaleOff_ + nOff * sizeof(uint64_t), curNAlign);
            LocalTensor<uint64_t> scaleFB(TPosition::C2PIPE2GM, 0, curNAlign);
            DataCopyParams sp;
            sp.blockCount = 1;
            sp.blockLen = static_cast<uint16_t>(CeilDiv(curNAlign * sizeof(uint64_t), 32));
            sp.srcStride = 0;
            sp.dstStride = 0;
            SetPostProcBufBlock(sp, PostProcBufBlockMode::PRE_QUANT);
            DataCopy<uint64_t>(scaleFB, scaleL1, sp);
            fixpParams.SetPreQuantAddr(CeilDiv(scaleFB.GetPhyAddr(), 128));
        }
        if (isVecRelu) {
            LocalTensor<float> reluL1(TPosition::B1, reluOff_ + nOff * sizeof(float), curNAlign);
            LocalTensor<float> reluFB(TPosition::C2PIPE2GM, 0, curNAlign);
            DataCopyParams rp;
            rp.blockCount = 1;
            rp.blockLen = static_cast<uint16_t>(CeilDiv(curNAlign * sizeof(float), 32));
            rp.srcStride = 0;
            rp.dstStride = 0;
            SetPostProcBufBlock(rp, PostProcBufBlockMode::PRE_RELU);
            DataCopy<float>(reluFB, reluL1, rp);
            fixpParams.SetPreReluAddr(CeilDiv(reluFB.GetPhyAddr(), 64));
        }
        SetFixPipeConfig(fixpParams);
    }

    // ---------------- Chunk compute ----------------
    __aicore__ inline void ComputeChunk(GM_ADDR y, uint32_t chunkIdx, uint32_t buf)
    {
        const uint32_t grid = hChunks_ * wChunks_;
        const uint32_t batchIdx = chunkIdx / grid;
        const uint32_t rem = chunkIdx % grid;
        const uint32_t hi = rem / wChunks_;
        const uint32_t wi = rem % wChunks_;
        const uint32_t curHo = (hi == hChunks_ - 1) ? hoTail_ : hoL0_;
        const uint32_t curWo = (wi == wChunks_ - 1) ? woTail_ : woL0_;
        ChunkWin w;
        CalcChunkWindow(w, hi, wi);

        // Per-chunk window fmatrix + local step positions (window row 0 is the
        // chunk's first needed virtual row, so h/wStartPos are always 0).
        ConvFMatrixParams fMatrixParams;
        fMatrixParams.SetHFmap(w.hiLoad);
        fMatrixParams.SetWFmap(w.wiLoad);
        fMatrixParams.SetLeftPaddingSize(w.padLeft);
        fMatrixParams.SetRightPaddingSize(w.padRight);
        fMatrixParams.SetTopPaddingSize(w.padTop);
        fMatrixParams.SetBottomPaddingSize(w.padBottom);
        SetConvFMatrix(fMatrixParams);
        ConvFMatrixStepPosParams stepPosParams;
        stepPosParams.SetHStartPos(0);
        stepPosParams.SetWStartPos(0);
        stepPosParams.SetHStep(static_cast<uint16_t>((curHo - 1) * tiling_->strideH + 1));
        stepPosParams.SetWStep(static_cast<uint16_t>((curWo - 1) * tiling_->strideW + 1));
        SetConvFMatrixStepPos(stepPosParams);

        for (uint32_t nOff = 0; nOff < co_; nOff += nL0_) {
            const uint32_t curN = (co_ - nOff < nL0_) ? (co_ - nOff) : nL0_;
            const uint32_t curNAlign = static_cast<uint32_t>(AlignB(curN, OL0B_N0));
            ConvKernelParams kernelParams;
            kernelParams.SetKernelNum(curN);
            SetConvKernel(kernelParams);
            RunKBlocks(y, batchIdx, hi, wi, buf, w, curHo, curWo, nOff, curN, curNAlign, extendParams);
            // Per-tile release: the next tile's slab wait consumes this.
            if (slabFullLoad_) {
                SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            }
        }
    }

    __aicore__ inline void RunKBlocks(GM_ADDR y, uint32_t batchIdx, uint32_t hi, uint32_t wi, uint32_t buf,
                                      const ChunkWin& w, uint32_t curHo, uint32_t curWo, uint32_t nOff,
                                      uint32_t curN, uint32_t curNAlign, const ExtendParams* extendParams)
    {
        const uint32_t winElems = w.hiLoad * w.wiLoad;
        const uint32_t cinBlkElems = k0_ * winElems; // A1 cin-block stride (chunk-local)
        ConvStrideParams strideParams;
        strideParams.SetLoop3DstStride(curWo * OL0B_STRIDE_FACTOR);
        strideParams.SetLoop4DstStride(curHo * curWo * OL0B_STRIDE_FACTOR);
        SetConvStridePara(strideParams);

        // B2 supply of the first K block issues BEFORE BT/FB: MTE1 is
        // in-order, the BT wait gates on the previous tile's last ConvFix
        // (deep in M) while the B2 pingpong wait is 2-deep free, so the
        // longer B2 copy must start first. Same rule for future scale/relu
        // FB copies (user requirement).
        LocalTensor<WeightT> bl0First = PrepareBL0First(nOff, curNAlign);
        if (tiling_->hasBias != 0) {
            LoadBiasToBT(nOff, curNAlign);
        }
        LoadScaleReluFB(nOff, curNAlign, extendParams);
        DoConvFix(0, buf, cinBlkElems, bl0First, kIters_ == 1);
        if (tiling_->hasBias != 0) {
            // Bias is consumed by the first K block only; release BT now so the
            // next N tile's BT copy can start while the remaining K blocks run.
            SetFlag<HardEvent::M_MTE1>(OL0B_EVT_BT);
        }
        for (uint32_t kIter = 1; kIter < kIters_; kIter++) {
            const bool isLastK = kIter == kIters_ - 1;
            if (isLastK) {
                strideParams.SetLoop3DstStride(curWo);
                strideParams.SetLoop4DstStride(curHo * curWo);
                SetConvStridePara(strideParams);
            }
            LocalTensor<WeightT> bl0 = PrepareBL0(kIter, nOff, curNAlign);
            DoConvFix(kIter, buf, cinBlkElems, bl0, isLastK);
        }
        const event_t fixEv = static_cast<event_t>(resFlag_ & 1);
        SetFlag<HardEvent::M_FIX>(fixEv);
        WaitFlag<HardEvent::M_FIX>(fixEv);
        DoFixpipe(y, batchIdx, hi, wi, curHo, curWo, nOff, curN);
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(resFlag_ & 1));
        if (extendParams != nullptr &&
            (tiling_->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT) ||
             tiling_->reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU))) {
            // All Fixpipes of this tile have consumed FB; next tile may overwrite it.
            SetFlag<HardEvent::FIX_MTE1>(OL0B_EVT_FB);
        }
    }

    // B2 supply: slab mode = pure offset advance; pingpong halves per K block
    __aicore__ inline LocalTensor<WeightT> PrepareBL0(uint32_t kIter, uint32_t nOff, uint32_t curNAlign)
    {
        if (slabFullLoad_) {
            LocalTensor<WeightT> bl0(TPosition::B2, 0, OL0B_L0B_BYTES / sizeof(WeightT));
            return bl0[kIter * curNAlign * kL0_];
        }
        const uint32_t buf = kIter & 1;
        const event_t ev = static_cast<event_t>(buf);
        WaitFlag<HardEvent::M_MTE1>(ev);
        LocalTensor<WeightT> bl0(TPosition::B2, buf * OL0B_L0B_HALF, OL0B_L0B_HALF / sizeof(WeightT));
        LocalTensor<WeightT> bl1(TPosition::B1, bl1Off_, bl1Bytes_ / sizeof(WeightT));
        Load2DBitModeParam param;
        param.SetMStartPosition(nOff / OL0B_N0);
        param.SetMStep(static_cast<uint16_t>(curNAlign / OL0B_N0));
        param.SetKStartPosition(kIter * b2ChunkBlks_);
        param.SetKStep(static_cast<uint16_t>(b2ChunkBlks_));
        param.SetSrcStride(static_cast<int32_t>(coBlocks_));
        param.SetDstStride(static_cast<uint16_t>(curNAlign / OL0B_N0));
        param.SetIfTranspose(false);
        LoadData<TPosition::B2, TPosition::B1, WeightT>(bl0, bl1, param);
        SetFlag<HardEvent::MTE1_M>(ev);
        WaitFlag<HardEvent::MTE1_M>(ev);
        return bl0;
    }

    __aicore__ inline void FullLoadBL0(uint32_t nOff, uint32_t curNAlign)
    {
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        LocalTensor<WeightT> bl0(TPosition::B2, 0, OL0B_L0B_BYTES / sizeof(WeightT));
        LocalTensor<WeightT> bl1(TPosition::B1, bl1Off_, bl1Bytes_ / sizeof(WeightT));
        Load2DBitModeParam param;
        param.SetMStartPosition(nOff / OL0B_N0);
        param.SetMStep(static_cast<uint16_t>(curNAlign / OL0B_N0));
        param.SetKStartPosition(0);
        param.SetKStep(static_cast<uint16_t>(kTotalAlign_ / k0_));
        param.SetSrcStride(static_cast<int32_t>(coBlocks_));
        param.SetDstStride(static_cast<uint16_t>(curNAlign / OL0B_N0));
        param.SetIfTranspose(false);
        LoadData<TPosition::B2, TPosition::B1, WeightT>(bl0, bl1, param);
        SetFlag<HardEvent::MTE1_M>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE1_M>(static_cast<event_t>(0));
    }

    // First B2 supply of an N tile, issued before BT (see RunKBlocks)
    __aicore__ inline LocalTensor<WeightT> PrepareBL0First(uint32_t nOff, uint32_t curNAlign)
    {
        if (slabFullLoad_) {
            FullLoadBL0(nOff, curNAlign);
            LocalTensor<WeightT> bl0(TPosition::B2, 0, OL0B_L0B_BYTES / sizeof(WeightT));
            return bl0[0];
        }
        return PrepareBL0(0, nOff, curNAlign);
    }

    __aicore__ inline void DoConvFix(uint32_t kIter, uint32_t a1Buf, uint32_t cinBlkElems,
                                     LocalTensor<WeightT>& bl0, bool isLastK)
    {
        const bool hasBias = tiling_->hasBias != 0;
        const bool isFirstK = kIter == 0;
        const bool singleK = kIters_ == 1;
        const uint32_t resHalf = resFlag_ & 1;
        const uint32_t halfElems = OL0B_CO1_HALF / sizeof(L0cT);
        const uint32_t resHalfBytes = resHalf * OL0B_CO1_HALF;
        bool waitFix = false;
        if (singleK) {
            waitFix = resFlag_ > 1;
        } else {
            waitFix = (kIter == 1) && (resFlag_ > kIters_ - 1);
        }
        if (waitFix) {
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>((resFlag_ ^ 1) & 1));
        }
        LocalTensor<FmapT> al1(TPosition::A1, a1Buf * a1BufBytes_, a1BufBytes_ / sizeof(FmapT));
        LocalTensor<FmapT> aBlk = al1[kIter * cinBlkElems];
        LocalTensor<L0cT> cl0(TPosition::CO1, 0, OL0B_CO1_BYTES / sizeof(L0cT));
        LocalTensor<OutT> l1Res(TPosition::CO1, resHalfBytes, OL0B_CO1_HALF / sizeof(OutT));
        ConvFixParams fixParams;
        fixParams.SetCin(static_cast<uint16_t>(isLastK ? cinTailBlk_ : k0_));
        if (singleK) {
            fixParams.SetPreQuantMode(OL0BGetPreQuantMode<OutT>(tiling_->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)));
            fixParams.SetPreReluMode(static_cast<ReluMode_t>(tiling_->reluMode0));
            if (hasBias) {
                LocalTensor<L0cT> biasBT(TPosition::C2, 0, coAlign_);
                WaitFlag<HardEvent::MTE1_M>(OL0B_EVT_BT);
                fixParams.SetBiasMatrixInitVal(false);
                fixParams.SetBiasMatrixBroadcast(true);
                ConvFix<OutT, FmapT, WeightT, L0cT>(l1Res, aBlk, bl0, biasBT, fixParams);
            } else {
                fixParams.SetBiasMatrixInitVal(true);
                fixParams.SetBiasMatrixBroadcast(false);
                ConvFix<OutT, FmapT, WeightT>(l1Res, aBlk, bl0, fixParams);
            }
        } else if (isFirstK) {
            fixParams.SetBiasMatrixInitVal(false);
            fixParams.SetBiasMatrixBroadcast(hasBias);
            if (hasBias) {
                LocalTensor<L0cT> biasBT(TPosition::C2, 0, coAlign_);
                WaitFlag<HardEvent::MTE1_M>(OL0B_EVT_BT);
                ConvFix<L0cT, FmapT, WeightT, L0cT>(cl0[resHalf * halfElems], aBlk, bl0, biasBT, fixParams);
            } else {
                ConvFix<L0cT, FmapT, WeightT, L0cT>(cl0[resHalf * halfElems], aBlk, bl0,
                                                    cl0[((resFlag_ + 1) & 1) * halfElems], fixParams);
            }
        } else {
            fixParams.SetBiasMatrixInitVal(false);
            fixParams.SetBiasMatrixBroadcast(false);
            fixParams.SetDependEnable(true);
            const uint32_t preHalfBytes = ((resFlag_ + 1) & 1) * OL0B_CO1_HALF;
            LocalTensor<L0cT> prevAcc(TPosition::CO1, preHalfBytes, halfElems);
            if (isLastK) {
                fixParams.SetPreQuantMode(OL0BGetPreQuantMode<OutT>(tiling_->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)));
                fixParams.SetPreReluMode(static_cast<ReluMode_t>(tiling_->reluMode0));
                ConvFix<OutT, FmapT, WeightT, L0cT>(l1Res, aBlk, bl0, prevAcc, fixParams);
            } else {
                ConvFix<L0cT, FmapT, WeightT, L0cT>(cl0[resHalf * halfElems], aBlk, bl0, prevAcc, fixParams);
            }
        }
        resFlag_++;
        if (!slabFullLoad_) {
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(kIter & 1));
        }
    }

    __aicore__ inline void DoFixpipe(GM_ADDR y, uint32_t batchIdx, uint32_t hi, uint32_t wi, uint32_t curHo,
                                     uint32_t curWo, uint32_t nOff, uint32_t curN)
    {
        const uint32_t curM = curHo * curWo;
        const bool wSplit = wChunks_ > 1; // chunk does not span the full output W
        const uint32_t resHalfBytes = (((resFlag_ & 1) ^ 1) * OL0B_CO1_HALF);
        LocalTensor<OutT> l1Res(TPosition::CO1, resHalfBytes, OL0B_CO1_HALF / sizeof(OutT));
        GlobalTensor<OutT> yGm;
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(y) + CalcOutOffset(batchIdx, nOff, hi, wi));
        FixPipeParams fp;
        if (wSplit) {
            fp.mSize = curWo;
            fp.params.srcNdStride = curWo;
            fp.params.ndNum = curHo;
            fp.params.dstNdStride = wo_;
        } else {
            fp.mSize = curM;
            fp.params.srcNdStride = 0;
            fp.params.ndNum = 1;
            fp.params.dstNdStride = 0;
        }
        fp.nSize = curN;
        fp.srcStride = curM;
        fp.dstStride = static_cast<uint32_t>(tiling_->orgHo * tiling_->orgWo);
        Fixpipe<OutT, OutT, CFG_COLUMN_MAJOR_FIXED_POINT>(yGm[0], l1Res, fp);
    }

    __aicore__ inline uint64_t CalcOutOffset(uint32_t batchIdx, uint32_t nOff, uint32_t hi, uint32_t wi) const
    {
        return static_cast<uint64_t>(batchIdx) * tiling_->orgHo * tiling_->orgWo * co_ +
               static_cast<uint64_t>(nOff) * tiling_->orgHo * tiling_->orgWo +
               static_cast<uint64_t>(hi) * hoL0_ * tiling_->orgWo +
               static_cast<uint64_t>(wi) * woL0_;
    }

protected:
    // Init-once members (chunk invariants)
    const Conv2DTilingData* tiling_ = nullptr;
    uint32_t cin_ = 0;
    uint32_t co_ = 0;
    uint32_t k0_ = 0;
    uint32_t cinAlign_ = 0;
    uint32_t coAlign_ = 0;
    uint32_t khkw_ = 0;
    uint32_t kTotalAlign_ = 0;
    uint32_t kL0_ = 0;
    uint32_t kIters_ = 0;
    uint32_t cinTailBlk_ = 0;
    uint32_t nL0_ = 0;
    uint32_t hoL0_ = 0;
    uint32_t woL0_ = 0;
    uint32_t ho_ = 0;
    uint32_t wo_ = 0;
    uint32_t batch_ = 0;
    uint32_t hChunks_ = 0;
    uint32_t wChunks_ = 0;
    uint32_t hoTail_ = 0;
    uint32_t woTail_ = 0;
    uint32_t coBlocks_ = 0;
    uint32_t b2ChunkBlks_ = 0;
    uint32_t dilKH_ = 0;
    uint32_t dilKW_ = 0;
    uint32_t maxWinElems_ = 0;
    uint32_t a1BufBytes_ = 0;
    uint32_t bl1Bytes_ = 0;
    uint32_t biasBytes_ = 0;
    uint32_t bl1Off_ = 0;
    uint32_t biasOff_ = 0;
    uint32_t scaleOff_ = 0;
    uint32_t reluOff_ = 0;
    uint32_t scaleBytes_ = 0;
    uint32_t reluBytes_ = 0;
    bool slabFullLoad_ = false;
    // Hot-path pingpong counter: CO1 half selector, advances per K block
    uint32_t resFlag_ = 0;
};

#endif // __NPU_ARCH__ == 5162
#endif // CONV2D_ONLY_L0B_MCHUNK_H
