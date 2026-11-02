/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file only_bl1_fullload_processor.h
 * \brief OnlyBL1FullLoadKernelProcessor: kernel-layer main loop for tilingKey=466
 *        (B full-resident BL1 + A-side M/K double split), plus BatchProcessor forwarding.
 *
 * Structured extraction of the baseline execution logic (design §2.3, baseline contract §6.2):
 *   IterateAll/IterateImplMMode/IterateK/ReduceKPreload
 *   (conv_common_func_arch35.h:299-350, conv_iterate_impl.h:374-465, 890-940)
 * Loop nesting: batch (BatchProcessor) x M-L1 (true loop) x M-L0/N-L0 (structural)
 *              x K-L0 (true loop, 72 microsteps @ rep).
 */

#ifndef ONLY_BL1_FULLLOAD_PROCESSOR_H
#define ONLY_BL1_FULLLOAD_PROCESSOR_H

#include "only_bl1_fullload_common.h"
#include "only_bl1_fullload_block_ctx.h"
#include "only_bl1_fullload_tile_ops.h"
#include "../full_mn_kernel/full_mn_kernel_processor.h"

namespace only_bl1_fullload {

// BatchProcessor forwarding (REUSE-AS-IS from full_mn: SetHF32Mode + batch loop wrapper).
template <typename BlockCtx, typename TilingData, typename OneProc>
using BatchProcessor = full_mn::BatchProcessor<BlockCtx, TilingData, OneProc>;

template <typename BlockCtx, typename TilingData>
struct OnlyBL1FullLoadKernelProcessor {
    using FmapT = typename BlockCtx::FmapType;
    using WeightT = typename BlockCtx::WeightType;
    using OutputT = typename BlockCtx::OutputType;
    using BiasT = typename BlockCtx::BiasType;
    using L0cT = typename BlockCtx::L0cType;
    static constexpr bool IS_FIXED_POINT = IsFixedPoint<BlockCtx>::value;

    // REUSE-AS-IS tools (full_mn, consumed via qualified names, source untouched)
    full_mn::LoadAL1SegTool<BlockCtx, TilingData> loadAl1Seg_;
    full_mn::LoadAL0Tool<BlockCtx> loadAl0_;
    full_mn::MmadTool<BlockCtx> mmad_;
    // NEW tools (only_bl1_fullload_tile_ops.h)
    LoadBL1FullTool<BlockCtx, TilingData> loadBl1Full_;
    LoadBiasL1SegTool<BlockCtx> loadBiasL1_;
    LoadBiasToBtSegTool<BlockCtx> loadBiasToBt_;
    SetupLoad3DSegTool<BlockCtx, TilingData> setupLoad3d_;
    LoadBL0SegTool<BlockCtx> loadBl0_;
    CopyOutSegTool<BlockCtx> copyOut_;

    // ===== buffers / queues (baseline ContextData idiom, conv_config.h:197-211) =====
    TPipe pipe_;
    TQue<QuePosition::A1, AL1_BUF_NUM> queueAL1_; // AL1 ping-pong (aL1SpaceSize bytes per buffer, host field)
    TQue<QuePosition::B1, BL1_BUF_NUM> queueBL1_;  // BL1 full-resident single buffer
    TQue<QuePosition::A1, 1> queueBiasL1_;
    TQue<TPosition::C2, 1> queueBiasBT_;
    TBuf<TPosition::A2> al0Buf_;
    TBuf<TPosition::B2> bl0Buf_;
    TBuf<TPosition::CO1> l0cBuf_;
    LocalTensor<FmapT> wholeAl0Tensor_;
    LocalTensor<WeightT> wholeBl0Tensor_;
    LocalTensor<L0cT> wholeCl0Tensor_;
    LocalTensor<WeightT> bl1_;  // dequeued once, resident across M-segments and batches
    LocalTensor<BiasT> biasL1_; // dequeued once (biasFullLoadFlag semantics), resident per kernel
    // kAL1fullload: AL1 dequeued at the first beat of each M-L1 segment, resident across that segment's
    // M-L0/N-L0 beats, freed once at the segment end (baseline ctx.al1 + IterateMFirstMMode:199-204).
    LocalTensor<FmapT> al1Resident_;
    bool buffersInited_ = false;
    bool bl1Loaded_ = false;

    __aicore__ inline void operator()(BlockCtx& bc, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y)
    {
        // ============ per-kernel once: InitBuffer + bias GM->L1 (ConvPreProcess equivalent) ==========
        if (!buffersInited_) {
            uint64_t bl1Bytes = static_cast<uint64_t>(tiling.nBL1) * tiling.kBL1 * sizeof(WeightT);
            pipe_.InitBuffer(queueAL1_, AL1_BUF_NUM, tiling.aL1SpaceSize); // byte unit, host field passthrough
            pipe_.InitBuffer(queueBL1_, BL1_BUF_NUM, static_cast<uint32_t>(bl1Bytes));
            pipe_.InitBuffer(al0Buf_, static_cast<uint32_t>(L0A_SIZE));
            pipe_.InitBuffer(bl0Buf_, static_cast<uint32_t>(L0B_SIZE));
            pipe_.InitBuffer(l0cBuf_, static_cast<uint32_t>(L0C_SIZE));
            wholeAl0Tensor_ = al0Buf_.template Get<FmapT>();
            wholeBl0Tensor_ = bl0Buf_.template Get<WeightT>();
            wholeCl0Tensor_ = l0cBuf_.template Get<L0cT>();
            if (tiling.hasBias != 0) {
                uint64_t biasl1Bytes = AlignB(static_cast<uint64_t>(bc.actualCo) * sizeof(BiasT),
                                               static_cast<uint64_t>(BLOCK_L0_N) * sizeof(BiasT));
                pipe_.InitBuffer(queueBiasL1_, 1, static_cast<uint32_t>(AlignB(biasl1Bytes, C0_SIZE)));
                uint64_t biasBtBytes = AlignB(static_cast<uint64_t>(tiling.nL0) * sizeof(L0cT),
                                              static_cast<uint64_t>(BT_SIZE));
                pipe_.InitBuffer(queueBiasBT_, 1, static_cast<uint32_t>(biasBtBytes));
            }
            buffersInited_ = true;
            // bias one-shot full load into L1 (explicit hasBias guard, baseline ConvPreProcess :208-217)
            if (tiling.hasBias != 0) {
                GlobalTensor<BiasT> biasGm;
                biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ BiasT*>(bias) +
                                       static_cast<uint64_t>(bc.nIdxStart));
                biasL1_ = queueBiasL1_.template AllocTensor<BiasT>();
                loadBiasL1_(biasL1_, biasGm, bc.actualCo);
                queueBiasL1_.EnQue(biasL1_);
                biasL1_ = queueBiasL1_.template DeQue<BiasT>();
            }
        }

        // ============ per-batch GM base addresses (CalcStartAddrMMode equivalent) ====================
        uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;
        uint64_t fmapOneBatchSize = static_cast<uint64_t>(tiling.cin) * tiling.hin * tiling.win;
        GlobalTensor<FmapT> fmapGmBase;
        fmapGmBase.SetGlobalBuffer(reinterpret_cast<__gm__ FmapT*>(x) +
                                   static_cast<uint64_t>(bc.batchIdx) * fmapOneBatchSize);
        GlobalTensor<WeightT> filterGm;
        filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ WeightT*>(filter) +
                                 static_cast<uint64_t>(bc.nIdxStart) * tiling.kh * tiling.kw * tiling.cin);
        uint64_t outputOneBatchSize = static_cast<uint64_t>(tiling.cout) * hwOut;
        GlobalTensor<OutputT> outputGmBase;
        outputGmBase.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT*>(y) +
                                     static_cast<uint64_t>(bc.batchIdx) * outputOneBatchSize +
                                     static_cast<uint64_t>(bc.nIdxStart) * hwOut + bc.mIdxStart);

        // ============ M/N/K derived loop variables (computed near use, design §6) ===================
        uint32_t mAL1Tail = bc.actualM % tiling.hoL1;
        mAL1Tail = mAL1Tail == 0 ? tiling.hoL1 : mAL1Tail;
        uint32_t ddr2l1LoopM = static_cast<uint32_t>(CeilDiv(bc.actualM, tiling.hoL1));
        uint32_t nBL1Tail = bc.actualCo % tiling.nBL1;
        nBL1Tail = nBL1Tail == 0 ? tiling.nBL1 : nBL1Tail;
        uint32_t nL0Tail = nBL1Tail % tiling.nL0;
        nL0Tail = nL0Tail == 0 ? tiling.nL0 : nL0Tail;
        uint32_t l12l0LoopN = static_cast<uint32_t>(CeilDiv(nBL1Tail, tiling.nL0));
        uint32_t currentNBL1 = nBL1Tail; // N-L1 degenerated (hasNL1IterFlag=false), tail-clipped per core
        uint32_t cinAligned = static_cast<uint32_t>(AlignB(tiling.singleCoreCi, BlockCtx::GK0));
        uint32_t kTotal = cinAligned * static_cast<uint32_t>(tiling.kh * tiling.kw);
        uint32_t ddr2l0LoopK = static_cast<uint32_t>(CeilDiv(kTotal, tiling.kL0));
        uint32_t multiKAL1 = static_cast<uint32_t>(CeilDiv(tiling.kAL1, tiling.kL0));
        uint32_t multiKBL1 = static_cast<uint32_t>(CeilDiv(tiling.kBL1, tiling.kL0));
        uint32_t kAL1Segs = static_cast<uint32_t>(CeilDiv(kTotal, tiling.kAL1));
        uint32_t kL0Tail = kTotal % tiling.kL0;
        kL0Tail = kL0Tail == 0 ? tiling.kL0 : kL0Tail;
        uint32_t kAL1AlignK0Tail = kTotal % tiling.kAL1;
        kAL1AlignK0Tail = kAL1AlignK0Tail == 0 ? tiling.kAL1 : kAL1AlignK0Tail;
        // Single K-L1 segment (baseline kAL1fullload, conv2d_v2_common_func.h:191). kAL1Segs==1 is the
        // equivalent form and also covers kTotal<kAL1 defensively, so the lastLoop* offsets are neither
        // computed nor used in that case (no ddr2l0LoopK-multiKAL1 uint32 underflow).
        bool kAL1fullload = (kAL1Segs == 1);
        uint32_t lastLoopKAL1StartPos = kAL1fullload ? 0 : (ddr2l0LoopK - multiKAL1);
        uint32_t lastLoopKAL1StartPosTail =
            kAL1fullload ? 0 : (ddr2l0LoopK - static_cast<uint32_t>(CeilDiv(kAL1AlignK0Tail, tiling.kL0)));
        bool exactDivide = (ddr2l0LoopK % multiKAL1 == 0);
        uint32_t k0FmapTail = static_cast<uint32_t>(C0_SIZE) / sizeof(FmapT);
        uint32_t alignCinATailInCore = static_cast<uint32_t>(AlignB(tiling.cinATailInCore, k0FmapTail));
        uint32_t dilatedKernelH = 1 + (static_cast<uint32_t>(tiling.kh) - 1) * tiling.dilationH;

        // L0 ping-pong events M_MTE1 0/1 are pre-armed (set + pool-occupied) by the TPipe ctor on AIC
        // (CANN 9.2 kernel_tpipe_impl_c310.h TPipe::Init). Do NOT re-set them full_mn-style here:
        // full_mn has no TPipe so its manual pre-set is required; with a TPipe member an extra set
        // defeats the WaitFlag<M_MTE1>(kIter&1) half-release protection (Mmad raced by Load3D ->
        // L0A ECC). Baseline Conv2dBase (TPipe + no manual pre-set) is the protocol contract.

        // ============ M-L1 outer loop (MITER_FIRST, rep=16 segments) =================================
        for (uint32_t mAL1Iter = 0; mAL1Iter < ddr2l1LoopM; mAL1Iter++) {
            uint32_t segM = (mAL1Iter == ddr2l1LoopM - 1) ? mAL1Tail : tiling.hoL1;

            // ---- CalcHiL1Pad equivalent (conv2d_v2_instr_impl.h:429-463) ----
            uint64_t currentM = bc.mIdxStart + static_cast<uint64_t>(mAL1Iter) * tiling.hoL1;
            uint64_t hoStartIdx = currentM / tiling.wout;
            uint64_t hoEndIdx = CeilDiv(currentM + segM, tiling.wout);
            uint64_t hiLoadL1 = (hoEndIdx - hoStartIdx - 1) * tiling.strideH + dilatedKernelH;
            uint64_t hiStartIdxWithPad = hoStartIdx * tiling.strideH;
            uint64_t hiEndIdxWithPad = hiStartIdxWithPad + hiLoadL1;
            int64_t hiIdx = static_cast<int64_t>(hiStartIdxWithPad) - tiling.padTop;
            bool allPadFlag = false;
            int32_t padTopL1 = 0;
            if (hiEndIdxWithPad <= tiling.padTop || hiStartIdxWithPad >= tiling.hin + tiling.padTop) {
                allPadFlag = true; // whole segment inside padding: zero-fill AL1 (baseline SetPadData)
            } else {
                if (hiStartIdxWithPad < tiling.padTop) {
                    padTopL1 = static_cast<int32_t>(tiling.padTop - hiStartIdxWithPad);
                    hiIdx = 0;
                    hiLoadL1 -= static_cast<uint64_t>(padTopL1);
                }
                if (hiEndIdxWithPad > tiling.hin + tiling.padTop) {
                    uint64_t padBottomL1 = hiEndIdxWithPad - (tiling.hin + tiling.padTop);
                    hiLoadL1 -= padBottomL1;
                }
            }
            GlobalTensor<FmapT> segFmapGm;
            if (!allPadFlag) {
                segFmapGm = fmapGmBase[static_cast<uint64_t>(hiIdx) * tiling.win];
            }

            // ---- M-L0 structural loop (rep degenerates to 1) ----
            uint32_t mAL0Tail = segM % tiling.hoL0;
            mAL0Tail = mAL0Tail == 0 ? tiling.hoL0 : mAL0Tail;
            uint32_t l12l0LoopM = static_cast<uint32_t>(CeilDiv(segM, tiling.hoL0));
            for (uint32_t mL0Iter = 0; mL0Iter < l12l0LoopM; mL0Iter++) {
                // ---- N-L0 structural loop (rep degenerates to 1; multi-pass supported) ----
                for (uint32_t nL0Iter = 0; nL0Iter < l12l0LoopN; nL0Iter++) {
                    RunCell(bc, tiling, segFmapGm, filterGm, outputGmBase, mAL1Iter, mL0Iter, nL0Iter, ddr2l1LoopM,
                            mAL0Tail, l12l0LoopM, nL0Tail, l12l0LoopN, hiLoadL1, padTopL1, allPadFlag, currentNBL1,
                            ddr2l0LoopK, multiKAL1, multiKBL1, kAL1Segs, kAL1fullload, kL0Tail, lastLoopKAL1StartPos,
                            lastLoopKAL1StartPosTail, exactDivide, alignCinATailInCore, hwOut);
                }
            }
        }
    }

private:
    // Zero-fill one AL1 buffer for an all-pad segment (baseline SetPadData, conv2d_v2_instr_base_impl.h:38-53)
    __aicore__ inline void ZeroAl1Pad(const TilingData& tiling, LocalTensor<FmapT>& al1) const
    {
        InitConstValueParams<FmapT> padParams(1, static_cast<uint16_t>(tiling.aL1SpaceSize / C0_SIZE), 0, 0);
        InitConstValue<FmapT>(al1, padParams);
    }

    // One (mAL1Iter, mL0Iter, nL0Iter) cell = one baseline M beat (IterateK + CopyOut).
    __aicore__ inline void RunCell(BlockCtx& bc, const TilingData& tiling, GlobalTensor<FmapT>& segFmapGm,
                                   GlobalTensor<WeightT>& filterGm, GlobalTensor<OutputT>& outputGmBase,
                                   uint32_t mAL1Iter, uint32_t mL0Iter, uint32_t nL0Iter, uint32_t ddr2l1LoopM,
                                   uint32_t mAL0Tail, uint32_t l12l0LoopM, uint32_t nL0Tail, uint32_t l12l0LoopN,
                                   uint64_t hiLoadL1, int32_t padTopL1, bool allPadFlag, uint32_t currentNBL1,
                                   uint32_t ddr2l0LoopK, uint32_t multiKAL1, uint32_t multiKBL1, uint32_t kAL1Segs,
                                   bool kAL1fullload, uint32_t kL0Tail, uint32_t lastLoopKAL1StartPos,
                                   uint32_t lastLoopKAL1StartPosTail, bool exactDivide, uint32_t alignCinATailInCore,
                                   uint64_t hwOut)
    {
        // ===== SetMNBeforeIterateK equivalent: current ML0/NL0 (raw + aligned) =====
        bool isML0Tail = (mAL1Iter == ddr2l1LoopM - 1) && (mL0Iter == l12l0LoopM - 1);
        uint32_t currentML0 = isML0Tail ? mAL0Tail : tiling.hoL0;
        uint32_t currentML0Align = isML0Tail ? static_cast<uint32_t>(AlignB(currentML0, BLOCK_L0_M)) : currentML0;
        bool isNL0Tail = (nL0Iter == l12l0LoopN - 1);
        uint32_t currentNL0 = isNL0Tail ? nL0Tail : tiling.nL0;
        uint32_t currentNL0Align = isNL0Tail ? static_cast<uint32_t>(AlignB(currentNL0, BLOCK_L0_N)) : currentNL0;
        uint32_t mStep = isNL0Tail ? currentNL0Align / BLOCK_L0_N : tiling.nStep;

        // ===== SetFirst equivalent: posM + Load3D per-cell invariants =====
        uint32_t posM = mL0Iter * tiling.hoL0 +
                        static_cast<uint32_t>((bc.mIdxStart + static_cast<uint64_t>(mAL1Iter) * tiling.hoL1) %
                                              tiling.wout);
        uint64_t load3dXtBase = 0;
        uint64_t load3dXmTmp = 0;
        setupLoad3d_(tiling, static_cast<uint32_t>(hiLoadL1), padTopL1, allPadFlag, currentML0, posM,
                     load3dXtBase, load3dXmTmp);

        // ===== IterateBiasScale equivalent: bias L1->BT once per cell (explicit hasBias guard) =====
        LocalTensor<L0cT> biasBT;
        if (tiling.hasBias != 0) {
            biasBT = queueBiasBT_.template AllocTensor<L0cT>();
            uint32_t biasL1Offset = nL0Iter * tiling.nL0; // biasFullLoadFlag: nBL1Iter*nBL1 + nL0Iter*nL0
            loadBiasToBt_(biasBT, biasL1_[biasL1Offset], currentNL0Align, tiling.fixedShiftValue);
            queueBiasBT_.EnQue(biasBT);
            biasBT = queueBiasBT_.template DeQue<L0cT>();
        }

        // ===== A first K-L1 segment GM->AL1 (Alloc -> load/zero-fill -> EnQue) =====
        LocalTensor<FmapT> al1;
        if (kAL1fullload) {
            if (mL0Iter == 0 && nL0Iter == 0) {
                // First beat of this M-L1 segment: load once + immediate DeQue (baseline :385-392,
                // loadAL1Flag semantics); AL1 then stays resident across the segment's M-L0/N-L0 beats.
                al1Resident_ = queueAL1_.template AllocTensor<FmapT>();
                if (allPadFlag) {
                    ZeroAl1Pad(tiling, al1Resident_);
                } else {
                    loadAl1Seg_(bc, tiling, static_cast<uint32_t>(hiLoadL1), 0, segFmapGm, 0, al1Resident_);
                }
                queueAL1_.EnQue(al1Resident_);
                al1Resident_ = queueAL1_.template DeQue<FmapT>();
            }
            al1 = al1Resident_; // reuse the resident AL1 within the same M-L1 segment
        } else {
            al1 = queueAL1_.template AllocTensor<FmapT>();
            if (allPadFlag) {
                ZeroAl1Pad(tiling, al1);
            } else {
                loadAl1Seg_(bc, tiling, static_cast<uint32_t>(hiLoadL1), 0, segFmapGm, 0, al1);
            }
            queueAL1_.EnQue(al1);
        }

        // ===== B full GM->BL1 once per kernel, at the first cell (kBL1fullload semantics) =====
        if (!bl1Loaded_) {
            bl1_ = queueBL1_.template AllocTensor<WeightT>();
            loadBl1Full_(tiling, filterGm, bl1_, currentNBL1);
            queueBL1_.EnQue(bl1_);
            bl1_ = queueBL1_.template DeQue<WeightT>();
            bl1Loaded_ = true;
        }

        // ===== SetInitialMmadParams equivalent =====
        MmadParams mp;
        mp.m = currentML0Align;
        mp.n = currentNL0Align;
        mp.k = tiling.kL0;
        mp.cmatrixInitVal = (tiling.hasBias == 0);
        mp.cmatrixSource = (tiling.hasBias != 0);
        mp.unitFlag = UNIT_FLAG_ENABLE_ONLY;
#if defined(__DAV_35_FAMILY__)
        if constexpr (IS_FIXED_POINT) {
            mp.fixShiftVal = tiling.fixedShiftValue; // A16W16 fixed-point shift (baseline IterateK :893-897)
        }
#endif

        // ===== K-L0 microstep loop (ReduceKPreload equivalent, rep=72) =====
        // Incrementing counters replace modulo: kInAL1 wraps exactly at segment boundaries.
        uint32_t kIter = 0;
        uint32_t kInAL1 = 0;
        uint32_t kSeg = 0;
        while (kIter < ddr2l0LoopK) {
            // ---- AL1 segment boundary scheduling (ReduceKPreloadFmapIter equivalent, :265-292) ----
            // kAL1fullload: whole block skipped (baseline guard `loadAL1Flag || !kAL1fullload`, :270) --
            // the single AL1 segment is already dequeued and resident; no free/alloc/enque/deque here.
            if (kInAL1 == 0 && !kAL1fullload) {
                if (kIter < lastLoopKAL1StartPos) {
                    if (kIter != 0) {
                        queueAL1_.FreeTensor(al1); // release previous segment (its Mmad may still overlap)
                    }
                    LocalTensor<FmapT> al1Next = queueAL1_.template AllocTensor<FmapT>(); // ping-pong other buf
                    if (allPadFlag) {
                        ZeroAl1Pad(tiling, al1Next);
                    } else {
                        loadAl1Seg_(bc, tiling, static_cast<uint32_t>(hiLoadL1), 0, segFmapGm, kSeg + 1, al1Next);
                    }
                    queueAL1_.EnQue(al1Next); // segment i+1 GM->AL1 (MTE2) overlaps segment i compute (MTE1/M)
                }
                if ((exactDivide && kIter == lastLoopKAL1StartPos) ||
                    (!exactDivide && kIter == lastLoopKAL1StartPosTail)) {
                    queueAL1_.FreeTensor(al1); // release segment before the last one
                }
                al1 = queueAL1_.template DeQue<FmapT>(); // take current segment (waits load completion)
            }

            // ---- posK/KStartPosition (baseline computes before tail override: regular kL0/kStep) ----
            uint32_t currentKL0 = (kIter == ddr2l0LoopK - 1) ? kL0Tail : tiling.kL0;
            uint32_t posK = kInAL1 * tiling.kL0;                          // K-element unit, in-segment offset
            uint32_t kStartPosition = (kIter % multiKBL1) * tiling.kStep; // k0-block unit within BL1

            // ---- LoadL0Module equivalent (ReduceKOpenL0AL0BPingPong :426-463, instruction-exact) ----
            uint8_t al0PingPongFlag = static_cast<uint8_t>(kIter & 1);
            event_t eventID = static_cast<event_t>(al0PingPongFlag);
            LocalTensor<FmapT> al0 =
                wholeAl0Tensor_[static_cast<uint64_t>(al0PingPongFlag) * L0A_HALF_SIZE / sizeof(FmapT)];
            WaitFlag<HardEvent::M_MTE1>(eventID); // wait previous Mmad on this half finished
            // channelSize per segment (design deviation 1: fixes baseline SetParams one-shot quirk)
            uint32_t channelSize = (kSeg == kAL1Segs - 1) ? alignCinATailInCore : tiling.cinAInCore;
            loadAl0_(al1, al0, posK, currentKL0, channelSize, load3dXtBase, load3dXmTmp);
            LocalTensor<WeightT> bl0 =
                wholeBl0Tensor_[static_cast<uint64_t>(al0PingPongFlag) * L0B_HALF_SIZE / sizeof(WeightT)];
            loadBl0_(bl1_, bl0, kStartPosition, currentKL0, tiling.nL1DivBlockSize, nL0Iter * tiling.nStep,
                     mStep);
            SetFlag<HardEvent::MTE1_M>(eventID);  // ensure L0 loads issued before Mmad
            WaitFlag<HardEvent::MTE1_M>(eventID); // wait L0A/L0B loads completed
            mp.k = currentKL0;
            mp.unitFlag = (kIter == ddr2l0LoopK - 1) ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
            mmad_(wholeCl0Tensor_, al0, bl0, mp);
            SetFlag<HardEvent::M_MTE1>(eventID); // release this half for the next load
            mp.cmatrixInitVal = false;           // first Mmad consumes BT(bias) init, then pure accumulate
            mp.cmatrixSource = false;

            kIter++;
            kInAL1++;
            if (kInAL1 == multiKAL1) {
                kInAL1 = 0;
                kSeg++;
            }
        }

        // ===== FreeL1Tensor equivalent: release AL1 last segment + biasBT (BL1/biasL1 stay resident) ==
        // kAL1fullload: no per-cell free (baseline FreeL1Tensor :546 skips); release once at the last
        // beat of this M-L1 segment (baseline IterateMFirstMMode:199-204).
        if (!kAL1fullload) {
            queueAL1_.FreeTensor(al1);
        } else if (mL0Iter == l12l0LoopM - 1 && nL0Iter == l12l0LoopN - 1) {
            queueAL1_.FreeTensor(al1Resident_);
        }
        if (tiling.hasBias != 0) {
            queueBiasBT_.FreeTensor(biasBT);
        }

        // ===== CopyOut equivalent: Fixpipe L0C -> GM once per cell =====
        // GM offset = (nL0Iter*nL0)*HoWo + mAL1Iter*hoL1 + mL0Iter*hoL0 (base holds batch/nIdx/mIdx)
        uint64_t cellOutOff = static_cast<uint64_t>(nL0Iter) * tiling.nL0 * hwOut +
                              static_cast<uint64_t>(mAL1Iter) * tiling.hoL1 +
                              static_cast<uint64_t>(mL0Iter) * tiling.hoL0;
        GlobalTensor<OutputT> cellOutGm = outputGmBase[cellOutOff];
        copyOut_(cellOutGm, wholeCl0Tensor_, currentML0, currentNL0, hwOut, tiling.fixedShiftValue);
    }
};

} // namespace only_bl1_fullload

#endif // ONLY_BL1_FULLLOAD_PROCESSOR_H
