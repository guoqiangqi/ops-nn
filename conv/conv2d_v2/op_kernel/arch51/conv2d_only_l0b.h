/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may refer to the License in the root of the software repository for the full text of the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV2D_ONLY_L0B_H
#define CONV2D_ONLY_L0B_H

#include "kernel_operator.h"
#include "../arch35/conv2d_v2_util.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)

using namespace AscendC;
using namespace conv;

// ---------------------------------------------------------------------------
// only_l0b: Ascend5162 conv2d full-load template (stage 1)
//
// Scope: groups=1, sequential batch, NHWC/NCHW fmap input, NCHW output,
// FRACTAL_Z weight, a16w16 / a8w8, optional bias (BT), scalar restore
// (deq = 1.0, no fixShiftVal on 5162). Vector/scalar quant-relu/clip paths
// belong to extend_conv2d wiring and are intentionally out of stage 1.
//
// Data path: GM --MTE2--> A1/B1(L1 512KB budget) --MTE1--> B2(L0B 16KB),
// ConvFix reads A1 directly (no L0A), accumulates int32 in CO1 (256KB,
// 128KB halves, b16 result view shares the byte offset), Fixpipe CO1 -> GM.
// K reduction: per cin C0-block, kL0 = k0 * kW * kH per ConvFix; N tile by
// nL0 (B2 capacity, structural); M chunk by hoL0 x woL0 (CO1 half capacity).
//
// Design refs: docs/Conv2dOnlyL0bDesign5162.md (+ §9 review record),
//              docs/Conv2dOnlyL0bDetailDesign5162.md
// API-shape ref: PR #9914 arch5162 conv iterate/instr impl (CANN 9.2.0).
// ---------------------------------------------------------------------------

constexpr uint32_t OL0B_L0B_BYTES = 16384;    // L0B 16KB
constexpr uint32_t OL0B_L0B_HALF = 8192;      // L0B pingpong half
constexpr uint32_t OL0B_CO1_BYTES = 262144;   // CO1 256KB
constexpr uint32_t OL0B_CO1_HALF = 131072;    // CO1 pingpong half (int32 accum / b16 result views)
constexpr uint32_t OL0B_L1_BUDGET = 524288;   // A1/B1 budget (768KB L1 - 256KB CO1)
constexpr uint32_t OL0B_N0 = 16;             // N0 fractal
constexpr uint32_t OL0B_M0 = 16;             // M0 alignment
constexpr uint32_t OL0B_SHIFT_VAL = 42;      // FixPipeConfig shiftValue (PR default)
constexpr uint32_t OL0B_BT_BLOCK = 32;       // BT copy block unit (bytes)
constexpr uint64_t OL0B_FLOAT_ONE = 1065353216UL; // = DEQ_SCALAR_ONE: packed float 1.0 (deq scalar)
constexpr uint32_t OL0B_STRIDE_FACTOR = 2;   // C0_SIZE / M0: A-side im2col stride factor

// Event allocation table (id spaces are per HardEvent pair):
//   MTE2_M       : 0 = A1 fmap load done (per batch, M consumes once)
//   M_MTE1       : 0/1 = B2 pingpong halves (or slab lifecycle), 2 = BT
//   MTE2_MTE1    : 0 = weight+bias landed, gates the whole MTE1 queue head
//   M_FIX/FIX_M  : 0/1 = CO1 pingpong halves
//   FIX_MTE1     : 0 = FB (ppbuf) free: last Fixpipe of the tile has consumed it
constexpr event_t OL0B_EVT_A1_DONE = static_cast<event_t>(0);
constexpr event_t OL0B_EVT_BT = static_cast<event_t>(2);
constexpr event_t OL0B_EVT_L1_MTE1 = static_cast<event_t>(0);
constexpr event_t OL0B_EVT_FB = static_cast<event_t>(0);

// Quant mode mapping: conv2d_v2 (no scale tensor) uses scalar restore deq 1.0;
// ExtendConv2D routes through this template with ExtendParams carrying the
// scale/relu/clip tensors (a16w16 -> DEQF16, a8w8 -> REQS8, Vector/Scalar).
template <typename OutT>
__aicore__ inline pre_quant_t OL0BGetPreQuantMode(bool vectorQuant)
{
    if constexpr (IsSameType<OutT, int8_t>::value) {
        return vectorQuant ? pre_quant_t::REQS8_Vector : pre_quant_t::REQS8_Scalar;
    } else {
        return vectorQuant ? pre_quant_t::DEQF16_Vector : pre_quant_t::DEQF16_Scalar;
    }
}

template <typename FmapT, typename WeightT, typename BiasT, typename OutT, bool IsNHWCin>
class Conv2dOnlyL0b {
public:
    using L0cT = int32_t; // 5162 cube result is fixed int32

    __aicore__ inline Conv2dOnlyL0b() = default;

    __aicore__ inline void Init(const Conv2DTilingData& tiling)
    {
        tiling_ = &tiling;
        InitDims();
        InitWindow();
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
        // Pipeline (weight first by design):
        //   MTE2 queue: [weight, bias, L1-gate-set, (per batch: fmap, A1-gate-set)]
        //   MTE1 queue: [L1-gate-wait, BT/B2 copies ...]  <- head gate opens as soon
        //               as weight+bias land, so BT/B2 preload OVERLAPS the fmap
        //               copy; the first ConvFix separately waits A1 on M.
        LoadWeightBiasL1(filter, bias);
        // MTE2 -> MTE1 dependency: B1/bias landed before any L1->B2/BT (MTE1) copy.
        // The wait is enqueued at the MTE1 queue head, so every later MTE1 op
        // (BT copy, B2 loads) queues behind it. Set once: B1 never reloads.
        SetFlag<HardEvent::MTE2_MTE1>(OL0B_EVT_L1_MTE1);
        WaitFlag<HardEvent::MTE2_MTE1>(OL0B_EVT_L1_MTE1);
        for (uint32_t batchIdx = 0; batchIdx < batch_; batchIdx++) {
            if (batchIdx > 0) {
                WaitFlag<HardEvent::M_MTE2>(OL0B_EVT_A1_DONE); // A1 consumed by all ConvFix
            }
            LoadFmapFull(x, batchIdx);
            SetFlag<HardEvent::MTE2_M>(OL0B_EVT_A1_DONE);
            WaitFlag<HardEvent::MTE2_M>(OL0B_EVT_A1_DONE); // A1 ready (enqueued on M)
            for (uint32_t nOff = 0; nOff < co_; nOff += nL0_) {
                uint32_t curN = (co_ - nOff < nL0_) ? (co_ - nOff) : nL0_;
                RunNTile(y, batchIdx, nOff, curN, extendParams);
            }
            SetFlag<HardEvent::M_MTE2>(OL0B_EVT_A1_DONE); // release A1 for next batch overwrite
        }
    }

private:
    // ---------------- Init ----------------
    __aicore__ inline void InitDims()
    {
        cin_ = static_cast<uint32_t>(tiling_->orgCi);
        co_ = static_cast<uint32_t>(tiling_->orgCo);
        k0_ = C0_SIZE / sizeof(WeightT); // b16 -> 16, b8 -> 32
        cinAlign_ = static_cast<uint32_t>(AlignB(cin_, k0_));
        coAlign_ = static_cast<uint32_t>(AlignB(co_, OL0B_N0));
        khkw_ = tiling_->kernelHxkernelW;
        kTotalAlign_ = cinAlign_ * khkw_;
        kL0_ = k0_ * khkw_;                 // K extent per ConvFix (PR 5162 semantics)
        kIters_ = kTotalAlign_ / kL0_;      // == cinAlign_ / k0_
        cinTailBlk_ = cin_ % k0_;
        cinTailBlk_ = cinTailBlk_ == 0 ? k0_ : cinTailBlk_;
        nL0_ = tiling_->nL0;
        hoL0_ = tiling_->hoL0;
        woL0_ = tiling_->woL0;
        ho_ = static_cast<uint32_t>(tiling_->singleCoreHo);
        wo_ = static_cast<uint32_t>(tiling_->singleCoreWo);
        batch_ = tiling_->batch;
        hChunks_ = static_cast<uint32_t>(CeilDiv(ho_, hoL0_));
        wChunks_ = static_cast<uint32_t>(CeilDiv(wo_, woL0_));
        hoTail_ = ho_ % hoL0_;
        hoTail_ = hoTail_ == 0 ? hoL0_ : hoTail_;
        woTail_ = wo_ % woL0_;
        woTail_ = woTail_ == 0 ? woL0_ : woTail_;
        coBlocks_ = coAlign_ / OL0B_N0;     // B1 row width in N blocks (Load2D srcStride)
        b2ChunkBlks_ = kL0_ / k0_;           // k0 blocks per K block (Load2D kStep)
    }

    __aicore__ inline void InitWindow()
    {
        const uint32_t dilKH = 1 + (tiling_->kernelH - 1) * tiling_->dilationH;
        const uint32_t dilKW = 1 + (tiling_->kernelW - 1) * tiling_->dilationW;
        // Full L1 window over the whole output extent (single chunk at L1 level)
        const uint32_t extentH = (ho_ - 1) * tiling_->strideH + dilKH;
        const uint32_t extentW = (wo_ - 1) * tiling_->strideW + dilKW;
        padTopL1_ = tiling_->padTop < extentH ? tiling_->padTop : extentH;
        const int32_t hiBottom = static_cast<int32_t>(extentH) - static_cast<int32_t>(tiling_->padTop);
        padBottomL1_ = hiBottom > static_cast<int32_t>(tiling_->orgHi) ?
            static_cast<uint32_t>(hiBottom - static_cast<int32_t>(tiling_->orgHi)) : 0;
        hiLoad_ = extentH - padTopL1_ - padBottomL1_;
        hiLoad_ = hiLoad_ > static_cast<uint32_t>(tiling_->orgHi) ? static_cast<uint32_t>(tiling_->orgHi) : hiLoad_;
        padLeftL1_ = tiling_->padLeft < extentW ? tiling_->padLeft : extentW;
        const int32_t wiRight = static_cast<int32_t>(extentW) - static_cast<int32_t>(tiling_->padLeft);
        padRightL1_ = wiRight > static_cast<int32_t>(tiling_->orgWi) ?
            static_cast<uint32_t>(wiRight - static_cast<int32_t>(tiling_->orgWi)) : 0;
        wiLoad_ = extentW - padLeftL1_ - padRightL1_;
        // GM row start skips the fully-padded top/left rows of the window
        hiStart_ = tiling_->padTop - padTopL1_;
        wiStart_ = tiling_->padLeft - padLeftL1_;
        cinBlkElems_ = k0_ * hiLoad_ * wiLoad_; // A1 stride between cin C0-blocks (elements)
        // Stage-1 scope guards: no relu/quant/clip inputs reach conv2d_v2, and the
        // window must contain at least one real row/col (pad >= kernel is rejected
        // host-side, same convention as small_kernel's IsSmallKernelBlocked).
        ascendc_assert((hiLoad_ > 0 && wiLoad_ > 0), "only_l0b: degenerate pad window");
        // ReLU/clip/quant mode check is deferred to InitQuantRelu (in Process)
        // where extendParams availability is known: with ExtendConv2D tensors
        // all modes (SCALAR/VECTOR relu, clip, quant) are supported; without
        // (conv2d_v2), only hardware-only modes (NORELU/NORMALRELU/NO_QUANT).
    }

    __aicore__ inline void InitL1Layout()
    {
        al1Bytes_ = cinAlign_ * hiLoad_ * wiLoad_ * sizeof(FmapT);
        bl1Bytes_ = kTotalAlign_ * coAlign_ * sizeof(WeightT);
        biasBytes_ = static_cast<uint32_t>(AlignB(co_ * sizeof(BiasT), ADDR_ALIGN_SIZE));
        // Scale (uint64_t per channel) and reluWeight (float per channel)
        // slots follow bias; sized only when the corresponding mode is active.
        const bool vecQuant = tiling_->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT);
        const bool vecRelu = tiling_->reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU);
        scaleBytes_ = vecQuant ? static_cast<uint32_t>(AlignB(co_ * sizeof(uint64_t), ADDR_ALIGN_SIZE)) : 0;
        reluBytes_ = vecRelu ? static_cast<uint32_t>(AlignB(co_ * sizeof(float), ADDR_ALIGN_SIZE)) : 0;
        bl1Off_ = static_cast<uint32_t>(AlignB(al1Bytes_, ADDR_ALIGN_SIZE));
        biasOff_ = bl1Off_ + static_cast<uint32_t>(AlignB(bl1Bytes_, ADDR_ALIGN_SIZE));
        scaleOff_ = biasOff_ + biasBytes_;
        reluOff_ = scaleOff_ + scaleBytes_;
        const uint32_t used = reluOff_ + reluBytes_;
        ascendc_assert((used <= OL0B_L1_BUDGET), "only_l0b: L1 budget overflow, used=%u", used);
        // CO1: per (M,N) tile, pingpong halves, int32 accumulation view
        const uint64_t maxM = AlignB(static_cast<uint64_t>(hoL0_) * woL0_, OL0B_M0);
        ascendc_assert((maxM * AlignB(nL0_, OL0B_N0) * sizeof(L0cT) * 2 <= OL0B_CO1_BYTES),
                       "only_l0b: CO1 capacity overflow");
        // B2 slab full-load: whole K x N-tile slab fits L0B -> one load per N tile,
        // zero per-K copy instructions; otherwise pingpong halves per K block.
        slabFullLoad_ = kTotalAlign_ * AlignB(nL0_, OL0B_N0) * sizeof(WeightT) <= OL0B_L0B_BYTES;
        if (!slabFullLoad_) {
            const uint64_t chunk = static_cast<uint64_t>(kL0_) * AlignB(nL0_, OL0B_N0) * sizeof(WeightT);
            ascendc_assert((chunk <= OL0B_L0B_HALF), "only_l0b: B2 pingpong half overflow");
        }
    }

    __aicore__ inline void InitGlobalConfigs()
    {
        // Kernel geometry: set once here, KernelNum updated per N tile
        ConvKernelParams kernelParams;
        kernelParams.SetWStride(tiling_->strideW);
        kernelParams.SetHStride(tiling_->strideH);
        kernelParams.SetWKernel(tiling_->kernelW);
        kernelParams.SetHKernel(tiling_->kernelH);
        kernelParams.SetWDilation(tiling_->dilationW);
        kernelParams.SetHDilation(tiling_->dilationH);
        kernelParams.SetKernelNum(nL0_);
        SetConvKernel(kernelParams);
        // L1 window fmatrix + padding value (a8w8: offsetx, a16w16: 0)
        ConvFMatrixParams fMatrixParams;
        fMatrixParams.SetHFmap(hiLoad_);
        fMatrixParams.SetWFmap(wiLoad_);
        fMatrixParams.SetLeftPaddingSize(padLeftL1_);
        fMatrixParams.SetRightPaddingSize(padRightL1_);
        fMatrixParams.SetTopPaddingSize(padTopL1_);
        fMatrixParams.SetBottomPaddingSize(padBottomL1_);
        SetConvFMatrix(fMatrixParams);
        FmapT padValue = 0;
        if constexpr (IsSameType<FmapT, int8_t>::value) {
            padValue = static_cast<FmapT>(tiling_->offsetx);
        }
        ConvPaddingBitModeParams<FmapT> paddingParams;
        paddingParams.SetPaddingValue(padValue);
        SetConvPadding(paddingParams);
        // Scalar restore default: deq = 1.0 (overridden by InitQuantRelu when
        // SCALAR_QUANT with a real scale tensor from ExtendConv2D)
        SetFixpipePreQuantFlag(OL0B_FLOAT_ONE);
        FixPipeConfigParams fixpParams;
        fixpParams.SetShiftValue(OL0B_SHIFT_VAL);
        fixpParams.SetRestorationCtrl(1);
        SetFixPipeConfig(fixpParams);
        // Event priming: B2 halves (pingpong mode) and BT are "free" before first use
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        SetFlag<HardEvent::M_MTE1>(OL0B_EVT_BT);
    }

    // ---------------- Quant / Relu (ExtendConv2D support) ----------------
    __aicore__ inline void InitQuantRelu(const ExtendParams* ep)
    {
        const uint8_t qMode = tiling_->quantMode0;
        const uint8_t rMode = tiling_->reluMode0;
        if (ep == nullptr) {
            // conv2d_v2 (no scale/relu/clip tensors): only hardware-only
            // modes allowed — NORELU(0)/NORMALRELU(1), NO_QUANT(0)
            ascendc_assert((rMode <= 1 && tiling_->clipMode0 == 0 && qMode == 0),
                           "only_l0b: SCALAR/VECTOR relu, clip, quant need ExtendConv2D tensors");
            return;
        }
        const bool isVecQuant = qMode == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT);
        const bool isVecRelu = rMode == static_cast<uint8_t>(ReluMode::VECTOR_RELU);
        // ep != nullptr: ExtendConv2D — all quant/relu/clip modes supported
        // SCALAR quant: read the deq scale once, override the 1.0 default
        if (qMode == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT)) {
            GlobalTensor<uint64_t> scaleGm;
            scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale0));
            SetFixpipePreQuantFlag(scaleGm.GetValue(0));
        }
        // VECTOR quant: stage the full scale tensor in L1 once (per-N-tile
        // FB copies happen in LoadScaleReluFB after the first B2 supply)
        if (isVecQuant) {
            GlobalTensor<uint64_t> scaleGm;
            scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale0));
            LocalTensor<uint64_t> scaleL1(TPosition::B1, scaleOff_, co_);
            DataCopyParams sp(1, static_cast<uint16_t>(co_ * sizeof(uint64_t)), 0, 0);
            DataCopy<uint64_t>(scaleL1, scaleGm[0], co_);
        }
        if (isVecRelu) {
            GlobalTensor<float> reluGm;
            reluGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight0));
            LocalTensor<float> reluL1(TPosition::B1, reluOff_, co_);
            DataCopyParams rp(1, static_cast<uint16_t>(co_ * sizeof(float)), 0, 0);
            DataCopy<float>(reluL1, reluGm[0], co_);
        }
        // SCALAR relu: read the alpha once (PR pattern: SetFixPipeReluAlpha)
        if (rMode == static_cast<uint8_t>(ReluMode::SCALAR_RELU)) {
            GlobalTensor<float> reluGm;
            reluGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight0));
            FixPipeLeakyReluAlphaParams reluAlpha;
            reluAlpha.SetPreValue(static_cast<uint32_t>(reluGm.GetValue(0)));
            SetFixPipeReluAlpha(reluAlpha);
        }
        // Clip (scalar): read the clip value once
        if (tiling_->clipMode0 == 1) { // ClipMode::SCALARCLIPRELU
            GlobalTensor<uint16_t> clipGm;
            clipGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(ep->clipValue0));
            FixpipeClipReluParams<uint16_t, uint16_t> clipParam;
            clipParam.preValue = clipGm.GetValue(0);
            SetFixPipeClipRelu(clipParam);
        }
    }

    // Per-N-tile FB (ppbuf) copies for vector quant/relu, issued AFTER the
    // first B2 supply (user requirement). Re-issues SetFixPipeConfig with the
    // FB addresses so every Fixpipe of this tile sees the landed copies.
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
            // Scale slice [nOff, nOff+curNAlign) from L1 to FB, PRE_QUANT mode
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

    // ---------------- GM -> L1 ----------------
    __aicore__ inline void LoadFmapFull(GM_ADDR x, uint32_t batchIdx)
    {
        LocalTensor<FmapT> al1(TPosition::A1, 0, al1Bytes_ / sizeof(FmapT));
        GlobalTensor<FmapT> fmapGm;
        if constexpr (IsNHWCin) {
            // NHWC [N,H,W,C]: channel contiguous; full-width window is one Nd
            const uint64_t gmOff = static_cast<uint64_t>(batchIdx) * tiling_->hin * tiling_->win * tiling_->cin +
                                   static_cast<uint64_t>(hiStart_) * tiling_->win * tiling_->cin +
                                   static_cast<uint64_t>(wiStart_) * tiling_->cin;
            fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x) + gmOff);
            Nd2NzParams p;
            p.ndNum = 1;
            p.nValue = hiLoad_ * wiLoad_;
            p.dValue = cin_;
            p.srcNdMatrixStride = 0;
            p.srcDValue = static_cast<uint32_t>(tiling_->cin);
            p.dstNzMatrixStride = 0;
            p.dstNzNStride = 1;
            p.dstNzC0Stride = hiLoad_ * wiLoad_;
            DataCopy<FmapT>(al1, fmapGm[0], p);
        } else {
            // NCHW [N,C,H,W]: channel-plane stride hin*win; full-width window is one Dn
            const uint64_t gmOff = static_cast<uint64_t>(batchIdx) * tiling_->cin * tiling_->hin * tiling_->win +
                                   static_cast<uint64_t>(hiStart_) * tiling_->win + wiStart_;
            fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x) + gmOff);
            Dn2NzParams p;
            p.dnNum = 1;
            p.nValue = hiLoad_ * wiLoad_;
            p.dValue = cin_;
            p.srcDnMatrixStride = 0;
            p.srcDValue = static_cast<uint32_t>(tiling_->hin * tiling_->win);
            p.dstNzMatrixStride = 0;
            p.dstNzNStride = 1;
            p.dstNzC0Stride = hiLoad_ * wiLoad_;
            DataCopy<FmapT>(al1, fmapGm[0], p);
        }
    }

    __aicore__ inline void LoadWeightBiasL1(GM_ADDR filter, GM_ADDR bias)
    {
        GlobalTensor<WeightT> filterGm;
        filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ WeightT*>(filter));
        LocalTensor<WeightT> bl1(TPosition::B1, bl1Off_, bl1Bytes_ / sizeof(WeightT));
        // FRACTAL_Z is N0-fractal aligned: whole weight contiguous in GM.
        // No MTE2_M event needed for the compute side: ConvFix waits on
        // MTE1_M (BT/B2 landed), and those MTE1 copies queue behind the
        // MTE2_MTE1 gate in Process, so weight is transitively landed.
        DataCopy<WeightT>(bl1, filterGm[0], bl1Bytes_ / sizeof(WeightT));
        if (tiling_->hasBias != 0) {
            GlobalTensor<BiasT> biasGm;
            biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ BiasT*>(bias));
            LocalTensor<BiasT> biasL1(TPosition::B1, biasOff_, co_);
            DataCopy<BiasT>(biasL1, biasGm[0], co_);
        }
    }

    __aicore__ inline void LoadBiasToBT(uint32_t nOff, uint32_t curNAlign)
    {
        WaitFlag<HardEvent::M_MTE1>(OL0B_EVT_BT); // BT released by previous tile
        LocalTensor<L0cT> biasBT(TPosition::C2, 0, coAlign_); // BT (1KB) region
        LocalTensor<BiasT> biasL1(TPosition::B1, biasOff_ + nOff * sizeof(BiasT), curNAlign);
        // blockLen is in 32B units; PR feeds the 16-aligned tile width so a tail
        // tile (curN < 16) never truncates to zero blocks (padded bytes unused).
        DataCopyParams btParams(1, static_cast<uint16_t>(curNAlign * sizeof(BiasT) / OL0B_BT_BLOCK), 0, 0);
        DataCopy<L0cT, BiasT>(biasBT, biasL1, btParams);
        SetFlag<HardEvent::MTE1_M>(OL0B_EVT_BT); // BT ready for cube
    }

    // ---------------- N tile ----------------
    __aicore__ inline void RunNTile(GM_ADDR y, uint32_t batchIdx, uint32_t nOff, uint32_t curN,
                                    const ExtendParams* extendParams)
    {
        const uint32_t curNAlign = static_cast<uint32_t>(AlignB(curN, OL0B_N0));
        ConvKernelParams kernelParams;
        kernelParams.SetKernelNum(curN);
        SetConvKernel(kernelParams); // incremental: only KernelNum varies per N tile
        // B2 supply of the first K block issues BEFORE the BT/FB copies: the
        // BT wait gates on the previous tile's last ConvFix (deep in the M
        // pipe) while the B2 pingpong wait is 2-deep free, so on the in-order
        // MTE1 queue the longer B2 copy must start first (user requirement:
        // bias/scale L0 moves go after LoadBL0).
        LocalTensor<WeightT> bl0First = PrepareBL0First(nOff, curNAlign);
        if (tiling_->hasBias != 0) {
            LoadBiasToBT(nOff, curNAlign);
        }
        LoadScaleReluFB(nOff, curNAlign, extendParams);
        for (uint32_t hi = 0; hi < hChunks_; hi++) {
            const uint32_t curHo = (hi == hChunks_ - 1) ? hoTail_ : hoL0_;
            for (uint32_t wi = 0; wi < wChunks_; wi++) {
                const uint32_t curWo = (wi == wChunks_ - 1) ? woTail_ : woL0_;
                const bool isLastMChunk = (hi == hChunks_ - 1) && (wi == wChunks_ - 1);
                RunMChunk(y, batchIdx, nOff, curN, curNAlign, hi, wi, curHo, curWo,
                          (hi == 0 && wi == 0) ? &bl0First : nullptr, isLastMChunk);
            }
        }
        if (slabFullLoad_) {
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0)); // release B2 slab
        }
        if (extendParams != nullptr &&
            (tiling_->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT) ||
             tiling_->reluMode0 == static_cast<uint8_t>(ReluMode::VECTOR_RELU))) {
            // All Fixpipes of this N tile have consumed FB; next tile may overwrite it.
            SetFlag<HardEvent::FIX_MTE1>(OL0B_EVT_FB);
        }
    }

    // ---------------- M chunk x K blocks ----------------
    __aicore__ inline void RunMChunk(GM_ADDR y, uint32_t batchIdx, uint32_t nOff, uint32_t curN,
                                      uint32_t curNAlign, uint32_t hi, uint32_t wi, uint32_t curHo,
                                      uint32_t curWo, LocalTensor<WeightT>* bl0First, bool isLastMChunk)
    {
        // L0-window fmatrix stepping: incremental start positions per M chunk
        ConvFMatrixStepPosParams stepPosParams;
        stepPosParams.SetHStartPos(static_cast<uint16_t>(hi * hoL0_ * tiling_->strideH));
        stepPosParams.SetWStartPos(static_cast<uint16_t>(wi * woL0_ * tiling_->strideW));
        stepPosParams.SetHStep(static_cast<uint16_t>((curHo - 1) * tiling_->strideH + 1));
        stepPosParams.SetWStep(static_cast<uint16_t>((curWo - 1) * tiling_->strideW + 1));
        SetConvFMatrixStepPos(stepPosParams);
        // A-side im2col stepping strides for this tile size (PR SetupParams)
        ConvStrideParams strideParams;
        strideParams.SetLoop3DstStride(curWo * OL0B_STRIDE_FACTOR);
        strideParams.SetLoop4DstStride(curHo * curWo * OL0B_STRIDE_FACTOR);
        SetConvStridePara(strideParams);

        for (uint32_t kIter = 0; kIter < kIters_; kIter++) {
            const bool isLastK = kIter == kIters_ - 1;
            if (isLastK) {
                // PR: tail block re-issues strides without the element-size factor
                strideParams.SetLoop3DstStride(curWo);
                strideParams.SetLoop4DstStride(curHo * curWo);
                SetConvStridePara(strideParams);
            }
            // kIter 0 of the first M chunk reuses the B2 supply hoisted before
            // the BT copy in RunNTile (both modes: slab view or pingpong load)
            LocalTensor<WeightT> bl0 =
                (kIter == 0 && bl0First != nullptr) ? *bl0First : PrepareBL0(kIter, nOff, curNAlign);
            DoConvFix(kIter, curN, bl0, isLastK);
            if (kIter == 0 && isLastMChunk && tiling_->hasBias != 0) {
                // Bias is consumed by the first K block of each M chunk. The last
                // M chunk's first ConvFix is the final consumer, so release BT now;
                // the next N tile's BT copy can overlap the remaining K blocks.
                SetFlag<HardEvent::M_MTE1>(OL0B_EVT_BT);
            }
        }
        // M -> FIX fence: fixpipe observes all ConvFix results of this tile
        const event_t fixEv = static_cast<event_t>(resFlag_ & 1);
        SetFlag<HardEvent::M_FIX>(fixEv);
        WaitFlag<HardEvent::M_FIX>(fixEv);
        DoFixpipe(y, batchIdx, nOff, curN, hi, wi, curHo, curWo);
        SetFlag<HardEvent::FIX_M>(static_cast<event_t>(resFlag_ & 1));
    }

    // First B2 supply of an N tile, issued before the BT copy (see RunNTile):
    // slab mode loads the whole-K slab, pingpong mode loads K block 0.
    __aicore__ inline LocalTensor<WeightT> PrepareBL0First(uint32_t nOff, uint32_t curNAlign)
    {
        if (slabFullLoad_) {
            FullLoadBL0(nOff, curNAlign);
            LocalTensor<WeightT> bl0(TPosition::B2, 0, OL0B_L0B_BYTES / sizeof(WeightT));
            return bl0[0];
        }
        return PrepareBL0(0, nOff, curNAlign);
    }

    // B2 supply: slab mode = pure offset advance (zero copy); pingpong halves per K block
    __aicore__ inline LocalTensor<WeightT> PrepareBL0(uint32_t kIter, uint32_t nOff, uint32_t curNAlign)
    {
        if (slabFullLoad_) {
            LocalTensor<WeightT> bl0(TPosition::B2, 0, OL0B_L0B_BYTES / sizeof(WeightT));
            return bl0[kIter * curNAlign * kL0_];
        }
        const uint32_t buf = kIter & 1; // per-tile reset half selector (PR: kIter & 0x1)
        const event_t ev = static_cast<event_t>(buf);
        WaitFlag<HardEvent::M_MTE1>(ev); // half consumed by the ConvFix two blocks back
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
        WaitFlag<HardEvent::MTE1_M>(ev); // handshake: B2 half landed before ConvFix issues
        return bl0;
    }

    __aicore__ inline void FullLoadBL0(uint32_t nOff, uint32_t curNAlign)
    {
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0)); // previous slab consumed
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
        WaitFlag<HardEvent::MTE1_M>(static_cast<event_t>(0)); // slab landed before first ConvFix
    }

    // ---------------- ConvFix accumulation ----------------
    __aicore__ inline void DoConvFix(uint32_t kIter, uint32_t curN, LocalTensor<WeightT>& bl0, bool isLastK)
    {
        const bool hasBias = tiling_->hasBias != 0;
        const bool isFirstK = kIter == 0;
        const bool singleK = kIters_ == 1;
        const uint32_t resHalf = resFlag_ & 1;
        const uint32_t halfElems = OL0B_CO1_HALF / sizeof(L0cT);
        const uint32_t resHalfBytes = resHalf * OL0B_CO1_HALF;
        // Wait until the CO1 half about to be written is released by the fixpipe
        // that read it earlier (PR Mad choreography, kh iteration dropped).
        bool waitFix = false;
        if (singleK) {
            waitFix = resFlag_ > 1;
        } else {
            waitFix = (kIter == 1) && (resFlag_ > kIters_ - 1);
        }
        if (waitFix) {
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>((resFlag_ ^ 1) & 1));
        }
        LocalTensor<FmapT> al1(TPosition::A1, 0, al1Bytes_ / sizeof(FmapT));
        LocalTensor<FmapT> aBlk = al1[kIter * cinBlkElems_];
        LocalTensor<L0cT> cl0(TPosition::CO1, 0, OL0B_CO1_BYTES / sizeof(L0cT));
        LocalTensor<OutT> l1Res(TPosition::CO1, resHalfBytes, OL0B_CO1_HALF / sizeof(OutT));
        ConvFixParams fixParams;
        fixParams.SetCin(static_cast<uint16_t>(isLastK ? cinTailBlk_ : k0_));
        if (singleK) {
            // single K block: direct output (bias variant if present)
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
            // first accumulate block: init from broadcast bias (BT) or from zero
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
            // accumulate: current half holds result, previous block result in the other half
            fixParams.SetBiasMatrixInitVal(false);
            fixParams.SetBiasMatrixBroadcast(false);
            fixParams.SetDependEnable(true);
            const uint32_t preHalfBytes = ((resFlag_ + 1) & 1) * OL0B_CO1_HALF;
            LocalTensor<OutT> prevRes(TPosition::CO1, preHalfBytes, OL0B_CO1_HALF / sizeof(OutT));
            if (isLastK) {
                fixParams.SetPreQuantMode(OL0BGetPreQuantMode<OutT>(tiling_->quantMode0 == static_cast<uint8_t>(QuantModeType::VECTOR_QUANT)));
                fixParams.SetPreReluMode(static_cast<ReluMode_t>(tiling_->reluMode0));
                // prev accumulation is int32-viewed; result lands as OutT in the same half
                LocalTensor<L0cT> prevAcc(TPosition::CO1, preHalfBytes, halfElems);
                ConvFix<OutT, FmapT, WeightT, L0cT>(l1Res, aBlk, bl0, prevAcc, fixParams);
            } else {
                LocalTensor<L0cT> prevAcc(TPosition::CO1, preHalfBytes, halfElems);
                ConvFix<L0cT, FmapT, WeightT, L0cT>(cl0[resHalf * halfElems], aBlk, bl0, prevAcc, fixParams);
            }
        }
        resFlag_++;
        if (!slabFullLoad_) {
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(kIter & 1)); // release B2 half
        }
    }

    // ---------------- Fixpipe out ----------------
    __aicore__ inline void DoFixpipe(GM_ADDR y, uint32_t batchIdx, uint32_t nOff, uint32_t curN,
                                      uint32_t hi, uint32_t wi, uint32_t curHo, uint32_t curWo)
    {
        const uint32_t curM = curHo * curWo;
        const bool wSplit = woL0_ < wo_;
        // final K block wrote half (resFlag_ - 1) & 1 == (resFlag_ & 1) ^ 1
        const uint32_t resHalfBytes = (((resFlag_ & 1) ^ 1) * OL0B_CO1_HALF);
        LocalTensor<OutT> l1Res(TPosition::CO1, resHalfBytes, OL0B_CO1_HALF / sizeof(OutT));
        GlobalTensor<OutT> yGm;
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutT*>(y) + CalcOutOffset(batchIdx, nOff, hi, wi));
        FixPipeParams fp;
        if (wSplit) {
            fp.mSize = curWo;
            fp.params.srcNdStride = curWo;
            fp.params.ndNum = curHo;
            fp.params.dstNdStride = wo_; // NCHW out: W direction stride
        } else {
            fp.mSize = curM;
            fp.params.srcNdStride = 0;
            fp.params.ndNum = 1;
            fp.params.dstNdStride = 0;
        }
        fp.nSize = curN;
        fp.srcStride = curM; // CO1 m-row stride: PR uses raw currentML0_ (not m0-aligned)
        fp.dstStride = static_cast<uint32_t>(tiling_->orgHo * tiling_->orgWo); // NCHW out: N plane stride
        // conv_util.h file-scope constant (field count tracks the arch macro); PR reuses it too
        Fixpipe<OutT, OutT, CFG_COLUMN_MAJOR_FIXED_POINT>(yGm[0], l1Res, fp);
    }

    __aicore__ inline uint64_t CalcOutOffset(uint32_t batchIdx, uint32_t nOff, uint32_t hi, uint32_t wi)
    {
        // NCHW out: [batch][co][ho][wo]
        return static_cast<uint64_t>(batchIdx) * tiling_->orgHo * tiling_->orgWo * co_ +
               static_cast<uint64_t>(nOff) * tiling_->orgHo * tiling_->orgWo +
               static_cast<uint64_t>(hi) * hoL0_ * tiling_->orgWo +
               static_cast<uint64_t>(wi) * woL0_;
    }

private:
    // Init-once members (chunk invariants; hot loop reads them as constants)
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
    uint32_t hiLoad_ = 0;
    uint32_t wiLoad_ = 0;
    uint32_t padTopL1_ = 0;
    uint32_t padBottomL1_ = 0;
    uint32_t padLeftL1_ = 0;
    uint32_t padRightL1_ = 0;
    uint32_t hiStart_ = 0;
    uint32_t wiStart_ = 0;
    uint32_t cinBlkElems_ = 0;
    uint32_t al1Bytes_ = 0;
    uint32_t bl1Bytes_ = 0;
    uint32_t biasBytes_ = 0;
    uint32_t bl1Off_ = 0;
    uint32_t biasOff_ = 0;
    uint32_t scaleOff_ = 0;
    uint32_t reluOff_ = 0;
    uint32_t scaleBytes_ = 0;
    uint32_t reluBytes_ = 0;
    bool slabFullLoad_ = false;
    // Hot-path pingpong counter: CO1 half selector, advances per K block (PR l1ResPingPongFlag)
    uint32_t resFlag_ = 0;
};

#endif // __NPU_ARCH__ == 5162
#endif // CONV2D_ONLY_L0B_H
