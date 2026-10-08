/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file turbo_quant_compress_latent.h
 * \brief ascend950 (arch35/regbase) kernel for TurboQuant 4-bit compression of the MLA KV latent.
 *
 * Byte-for-byte compatible with the ascend910b implementation in ../turbo_quant_compress_latent.h:
 * same slot layout (nibbles packed two per byte in dim order, low nibble first, fp16 scale at
 * slot[headDim/2, headDim/2 + 2)), same output_mode semantics, same NaN/Inf edge behaviour (it
 * emerges from mirroring the arithmetic: u = x * (1 / norm)).
 *
 * Differences from the 910b kernel, all register-level:
 *  - compute runs on vector registers via LoadAlign/StoreAlign instead of whole-tensor UB ops, so the
 *    u / sel / one / mask / tmp round-trip buffers disappear and the per-token UB cost drops to
 *    inQ + nib + slot;
 *  - the nearest-centroid chain uses Reg::Compares<CMPMODE::GE> + Select accumulate;
 *  - all per-token FP math (the eps add, sqrt, reciprocal, mode-1 correction) runs on vector
 *    instructions -- VL1-masked on lane 0 or full-lane on broadcast operands (rms_norm ComputeRstd
 *    pattern); the regbase scalar unit does no FP math and simulators skip scalar-domain FP entirely;
 *  - the int4 pack has no Cast<int4b_t> analogue on regbase: nibbles stay exact small integers in
 *    fp32, the two nibbles of a byte are collected with Reg::Gather (indices built in-register with
 *    Arange -> u32 reinterpret), combined arithmetically as byte = nib[2k] + 16 * nib[2k + 1], and
 *    narrowed through the half -> uint8 (RINT) cast chain before a DIST_PACK4_B32 store. uint8 holds
 *    the full [0, 255] byte exactly, so the written bits match the 910b hardware pack (which packs
 *    indices 8..15 as the same 4-bit patterns) without relying on NO_SAT out-of-range behavior.
 *  - the fp16 scale bytes are narrowed with a vector Cast + DIST_FIRST_ELEMENT_B16 store instead of
 *    a scalar conversion (current simulators skip the scalar fp32 -> fp16 instruction).
 */

#ifndef TURBO_QUANT_COMPRESS_LATENT_REGBASE_H
#define TURBO_QUANT_COMPRESS_LATENT_REGBASE_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace TurboQuantCompressLatentRegbase {
using namespace AscendC;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

constexpr uint32_t N_CENT = 16;
constexpr uint32_t ALIGN_BYTES = 64;
constexpr uint32_t SCALE_BYTES = 2;
// Keep in sync with TQ_COMPRESS_MAX_TOKENS_PER_BATCH in the tiling header. 24 = measured ascend950
// saturation knee (~20) plus margin; K24 is 7.5% faster than the old A2 carry-over cap of 12.
constexpr uint32_t MAX_TOKENS_PER_BATCH = 24;
// Each token's L2 norm reduces into its own 64B-aligned slot: +0 holds the final (mode-1 corrected)
// norm, +8 stages the codebook-norm sum during mode-1 correction.
constexpr uint32_t NORM_SLOT_FLOATS = 16;
constexpr float NORM_EPS = 1e-16f;
constexpr uint32_t OUTPUT_MODE_COMPACT_CORRECTED = 1;

constexpr uint32_t vlFp32 = GetVecLen() / sizeof(float);

constexpr AscendC::Reg::CastTrait castTraitF32ToF16Rint = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// uint8 dst keeps every byte value in [0, 255] exactly in range: no reliance on what a NO_SAT
// signed narrowing does out of range (dav_3510 vconv narrowing matrix lists Tuple<uint8_t, half>).
constexpr AscendC::Reg::CastTrait castTraitF16ToU8Rint = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// float -> int16 -> uint32 Gather-index hop: dav_3510 has no direct float -> uint32 cast tuple,
// but both hop legs are listed in the vconv matrix. nib in [0, 15] is an exact small integer, so
// RINT is lossless through the whole chain.
constexpr AscendC::Reg::CastTrait castTraitF32ToI16Rint = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr AscendC::Reg::CastTrait castTraitI16ToU32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

__aicore__ inline uint32_t AlignUpTo(uint32_t value, uint32_t align) { return (value + align - 1) / align * align; }

class KernelTurboQuantCompressLatentRegbase {
public:
    __aicore__ inline KernelTurboQuantCompressLatentRegbase(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR latent, GM_ADDR centroids, GM_ADDR slotOut, uint32_t numTokens,
                                uint32_t tokensPerCore, uint32_t headDim, uint32_t outputSlotSize,
                                uint32_t tokensPerBatch, uint32_t outputMode)
    {
        numTokens_ = numTokens;
        headDim_ = headDim;
        packedBytes_ = headDim / 2;
        slotSize_ = AlignUpTo(packedBytes_ + SCALE_BYTES, ALIGN_BYTES);
        outputSlotSize_ = outputSlotSize;
        compactCorrected_ = outputMode == OUTPUT_MODE_COMPACT_CORRECTED;
        batch_ = tokensPerBatch < 1 ? 1 : tokensPerBatch;
        if (batch_ > MAX_TOKENS_PER_BATCH) {
            batch_ = MAX_TOKENS_PER_BATCH;
        }

        uint32_t coreIdx = GetBlockIdx();
        tokStart_ = coreIdx * tokensPerCore;
        tokEnd_ = tokStart_ + tokensPerCore;
        if (tokEnd_ > numTokens_) {
            tokEnd_ = numTokens_;
        }

        latentGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(latent));
        centGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(centroids));
        slotGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(slotOut));

        // Register-resident compute only needs the input, the nibble staging area and the slot in UB.
        uint32_t batchElems = batch_ * headDim_;
        uint32_t fp32Bytes = AlignUpTo(batchElems * sizeof(float), ALIGN_BYTES);
        uint32_t slotBytes = AlignUpTo(batch_ * slotSize_, ALIGN_BYTES);
        uint32_t normBytes = AlignUpTo(batch_ * NORM_SLOT_FLOATS * sizeof(float), ALIGN_BYTES);
        uint32_t centBytes = AlignUpTo(N_CENT * sizeof(float), ALIGN_BYTES);

        pipe_->InitBuffer(inQ_, 1, fp32Bytes);
        pipe_->InitBuffer(outQ_, 1, slotBytes);
        pipe_->InitBuffer(nibBuf_, fp32Bytes);
        pipe_->InitBuffer(normBuf_, normBytes);
        pipe_->InitBuffer(centBuf_, centBytes);

        LocalTensor<float> cent = centBuf_.Get<float>();
        DataCopy(cent, centGm_, N_CENT);
        // Precise MTE2 -> scalar sync for the one dependency that exists here: the scalar GetValue
        // reads below waiting on this 64B copy (WaitPreBlockCalc pattern). No full-core barrier:
        // nothing else is in flight after InitBuffer, and the bnd_ midpoint math is scalar-domain
        // only -- the VF scopes in Compute consume it after Init returns, in issue order.
        event_t centReady = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(centReady);
        WaitFlag<HardEvent::MTE2_S>(centReady);
        for (uint32_t i = 0; i < N_CENT; ++i) {
            centVal_[i] = cent.GetValue(i);
        }
        for (uint32_t i = 0; i + 1 < N_CENT; ++i) {
            // 15 midpoint boundaries; counting how many a value exceeds yields the nearest-centroid index
            bnd_[i] = (centVal_[i] + centVal_[i + 1]) * 0.5f;
        }
    }

    __aicore__ inline void Process()
    {
        for (uint32_t t = tokStart_; t < tokEnd_; t += batch_) {
            uint32_t count = tokEnd_ - t;
            if (count > batch_) {
                count = batch_;
            }
            CopyIn(t, count);
            Compute(count);
            CopyOut(t, count);
        }
    }

private:
    __aicore__ inline void CopyIn(uint32_t t, uint32_t count)
    {
        LocalTensor<float> in = inQ_.AllocTensor<float>();
        DataCopy(in, latentGm_[static_cast<uint64_t>(t) * headDim_], count * headDim_);
        inQ_.EnQue(in);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        LocalTensor<float> in = inQ_.DeQue<float>();
        LocalTensor<uint8_t> slot = outQ_.AllocTensor<uint8_t>();
        LocalTensor<float> nib = nibBuf_.Get<float>();
        LocalTensor<float> norm = normBuf_.Get<float>();
        LocalTensor<float> cent = centBuf_.Get<float>();
        __ubuf__ float* inAddr = (__ubuf__ float*)in[0].GetPhyAddr();
        __ubuf__ float* nibAddr = (__ubuf__ float*)nib.GetPhyAddr();
        __ubuf__ float* normAddr = (__ubuf__ float*)norm.GetPhyAddr();
        __ubuf__ uint8_t* slotAddr = (__ubuf__ uint8_t*)slot[0].GetPhyAddr();
        __ubuf__ float* centAddr = (__ubuf__ float*)cent.GetPhyAddr();

        const uint32_t chunksPerToken = headDim_ / vlFp32;
        const uint32_t byteChunks = packedBytes_ / vlFp32;
        // The ccec vector-loop pattern inside __VEC_SCOPE__ requires uint16_t induction vars and bounds.
        const uint16_t tokenLoop = static_cast<uint16_t>(count);
        const uint16_t chunkLoop = static_cast<uint16_t>(chunksPerToken);
        const uint16_t byteLoop = static_cast<uint16_t>(byteChunks);
        // Slot address math runs once on the scalar side (review request): constant divisions stay
        // out of the __VEC_SCOPE__ loop bodies and reach the VF as plain register operands.
        const uint32_t slotHalfs = slotSize_ / sizeof(half);
        const uint32_t padHalfStart = packedBytes_ / sizeof(half);

        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> sq;
            RegTensor<float> acc;
            RegTensor<float> normReg;
            RegTensor<half> zeroHalf;
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();

            // Mode 0 writes the whole slot out: zero [packedBytes_, slotSize_) up front -- 64B aligned
            // start, exactly 32 halfs, one masked store (a tail-only store starting at byte 258 is
            // 2-byte aligned and faults on device). The fp16 scale store overwrites the first 2
            // bytes later; mode 1 never copies the pad.
            if (!compactCorrected_) {
                uint32_t tailHalfs = (slotSize_ - packedBytes_) / sizeof(half);
                MaskReg pregTail = UpdateMask<half>(tailHalfs);
                Duplicate(zeroHalf, static_cast<half>(0), pregTail);
                for (uint16_t i = 0; i < tokenLoop; i++) {
                    StoreAlign((__ubuf__ half*)slotAddr + i * (slotSize_ / sizeof(half)) + packedBytes_ / sizeof(half),
                               zeroHalf, pregTail);
                }
                // Store-store, not store-load: no VF load below ever reads the pad. The ordering
                // that matters is write-after-write against the fp16 scale store, which later
                // overwrites slot bytes [packedBytes_, packedBytes_ + 2) inside the zeroed region.
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_STORE>();
            }

            // Per-token L2 norm, fully in vector domain (the regbase scalar unit does no FP math):
            // the eps add and the sqrt run on lane 0 only (rms_norm ComputeRstd pattern).
            for (uint16_t i = 0; i < tokenLoop; i++) {
                Duplicate(acc, 0.0f, pregMain);
                for (uint16_t c = 0; c < chunkLoop; c++) {
                    LoadAlign(x, inAddr + i * headDim_ + c * vlFp32);
                    Mul(sq, x, x, pregMain);
                    Add(acc, acc, sq, pregMain);
                }
                ReduceSum(normReg, acc, pregMain);
                Adds(normReg, normReg, NORM_EPS, pregMerge);
                Sqrt(normReg, normReg, pregMerge);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(normAddr + i * NORM_SLOT_FLOATS, normReg,
                                                                     pregMerge);
            }
            // The store->load fence must live INSIDE the __VEC_SCOPE__: a function-level (out-of-scope)
            // LocalMemBar miscompiles on this ccec build and faults the vector core on device.
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        }

        // Nearest-centroid chain: nib[d] = #{boundaries <= u[d]} with u = x * broadcast(1 / norm).
        // 1 / norm is a full-lane vector Div on broadcast operands (lane-wise IEEE division, identical
        // to the 910b scalar reciprocal); the 15 boundary comparisons are unrolled with literal
        // indexes so the bnd_ loads stay loop-invariant and get hoisted out of the vector region.
        // MicroAPI Compares yields a mask, so counting mirrors the 910b three-step idiom
        // Select(sel = mask ? 1 : 0) + Add(nib, nib, sel); muxing straight into nib (the b15 bug)
        // collapses the count to a 0/1 indicator.
        __VEC_SCOPE__
        {
            RegTensor<float> x;
            RegTensor<float> u;
            RegTensor<float> nibReg;
            RegTensor<float> one;
            RegTensor<float> zeroF;
            RegTensor<float> sel;
            RegTensor<float> normV;
            RegTensor<float> invNorm;
            MaskReg cmp;
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            Duplicate(one, 1.0f, pregMain);
            Duplicate(zeroF, 0.0f, pregMain);
#define TQ_COUNT_BOUNDARY(B)                                               \
    AscendC::Reg::Compares<float, CMPMODE::GE>(cmp, u, bnd_[B], pregMain); \
    Select(sel, one, zeroF, cmp);                                          \
    Add(nibReg, nibReg, sel, pregMain);
            for (uint16_t i = 0; i < tokenLoop; i++) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(normV, normAddr + i * NORM_SLOT_FLOATS);
                Div(invNorm, one, normV, pregMain);
                for (uint16_t c = 0; c < chunkLoop; c++) {
                    LoadAlign(x, inAddr + i * headDim_ + c * vlFp32);
                    Mul(u, x, invNorm, pregMain);
                    Duplicate(nibReg, 0.0f, pregMain);
                    TQ_COUNT_BOUNDARY(0)
                    TQ_COUNT_BOUNDARY(1)
                    TQ_COUNT_BOUNDARY(2)
                    TQ_COUNT_BOUNDARY(3)
                    TQ_COUNT_BOUNDARY(4)
                    TQ_COUNT_BOUNDARY(5)
                    TQ_COUNT_BOUNDARY(6)
                    TQ_COUNT_BOUNDARY(7)
                    TQ_COUNT_BOUNDARY(8)
                    TQ_COUNT_BOUNDARY(9)
                    TQ_COUNT_BOUNDARY(10)
                    TQ_COUNT_BOUNDARY(11)
                    TQ_COUNT_BOUNDARY(12)
                    TQ_COUNT_BOUNDARY(13)
                    TQ_COUNT_BOUNDARY(14)
#undef TQ_COUNT_BOUNDARY
                    StoreAlign(nibAddr + i * headDim_ + c * vlFp32, nibReg, pregMain);
                }
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        }

        if (compactCorrected_) {
            // The read side reconstructs centroid[nibble] * scale. Correct the original latent norm by
            // the selected codebook vector norm so the reconstructed row retains the intended magnitude.
            __VEC_SCOPE__
            {
                RegTensor<float> nibIn;
                RegTensor<int16_t> nibI16;
                RegTensor<uint32_t> nibIdx;
                RegTensor<float> val;
                RegTensor<float> acc;
                RegTensor<float> normReg;
                MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
                MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
                for (uint16_t i = 0; i < tokenLoop; i++) {
                    Duplicate(acc, 0.0f, pregMain);
                    for (uint16_t c = 0; c < chunkLoop; c++) {
                        LoadAlign(nibIn, nibAddr + i * headDim_ + c * vlFp32);
                        // nib IS the centroid index (the 910b ladder resolved cent[max C <= nib] =
                        // cent[nib] over 15 Duplicate/Compare/Select rounds), so a single
                        // data-indexed Gather reads cent[nib] straight out of the resident codebook.
                        // Index hop float -> int16 -> uint32: no direct float -> uint32 tuple on
                        // dav_3510; nib in [0, 15] is an exact small integer, RINT is lossless.
                        Cast<int16_t, float, castTraitF32ToI16Rint>(nibI16, nibIn, pregMain);
                        Cast<uint32_t, int16_t, castTraitI16ToU32>(nibIdx, nibI16, pregMain);
                        AscendC::Reg::Gather(val, centAddr, nibIdx, pregMain);
                        Mul(val, val, val, pregMain);
                        Add(acc, acc, val, pregMain);
                    }
                    ReduceSum(normReg, acc, pregMain);
                    // slot + 8 stages the codebook sum clear of the norm at slot + 0
                    Adds(normReg, normReg, NORM_EPS, pregMerge);
                    Sqrt(normReg, normReg, pregMerge);
                    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(normAddr + i * NORM_SLOT_FLOATS + 8, normReg,
                                                                         pregMerge);
                }
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            }

            // corrected norm = norm / sqrt(codebook sum + eps): lane-0 arithmetic, written back over
            // the slot + 0 norm so the scale pass picks up the corrected value.
            __VEC_SCOPE__
            {
                RegTensor<float> normB;
                RegTensor<float> cbSqrt;
                MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
                MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
                for (uint16_t i = 0; i < tokenLoop; i++) {
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(normB, normAddr + i * NORM_SLOT_FLOATS);
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(cbSqrt, normAddr + i * NORM_SLOT_FLOATS + 8);
                    Div(normB, normB, cbSqrt, pregMain);
                    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(normAddr + i * NORM_SLOT_FLOATS, normB,
                                                                         pregMerge);
                }
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            }
        }

        // int4 pack without Cast<int4b_t>: byte k = nib[2k] + 16 * nib[2k + 1], assembled from exact
        // small-integer fp32 lanes via two Gathers, then narrowed through half -> uint8 (RINT) to a
        // DIST_PACK4_B32 store. uint8 keeps [0, 255] exactly in range, so the packed byte pattern
        // never depends on NO_SAT out-of-range narrowing behavior. The low nibble holds the even
        // dim, matching the 910b layout. Indices are generated in-register with Arange
        // (soft_margin_loss_reduce pattern), reinterpreted to u32 for the index math (Gather
        // requires u16/u32 indices per the dav_3510 static_assert matrix).
        __VEC_SCOPE__
        {
            RegTensor<float> evenNib;
            RegTensor<float> oddNib;
            RegTensor<float> byteF;
            RegTensor<half> byteH;
            RegTensor<uint8_t> byteU8;
            RegTensor<int32_t> arangeIdx;
            RegTensor<uint32_t> evenIdx;
            RegTensor<uint32_t> oddIdx;
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            // Gather indices must be u16/u32 (device constraint); the u32 mask keys the index math.
            MaskReg pregIdx = CreateMask<uint32_t, MaskPattern::ALL>();
            for (uint16_t i = 0; i < tokenLoop; i++) {
                for (uint16_t c = 0; c < byteLoop; c++) {
                    AscendC::Reg::Arange(arangeIdx, static_cast<int32_t>(c * vlFp32));
                    evenIdx = (RegTensor<uint32_t>&)arangeIdx;
                    AscendC::Reg::Muls(evenIdx, evenIdx, static_cast<uint32_t>(2), pregIdx);
                    AscendC::Reg::Adds(oddIdx, evenIdx, static_cast<uint32_t>(1), pregIdx);
                    AscendC::Reg::Gather(evenNib, nibAddr + i * headDim_, evenIdx, pregMain);
                    AscendC::Reg::Gather(oddNib, nibAddr + i * headDim_, oddIdx, pregMain);
                    Muls(oddNib, oddNib, 16.0f, pregMain);
                    Add(byteF, evenNib, oddNib, pregMain);
                    Cast<half, float, castTraitF32ToF16Rint>(byteH, byteF, pregMain);
                    Cast<uint8_t, half, castTraitF16ToU8Rint>(byteU8, byteH, pregMain);
                    StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(
                        (__ubuf__ uint8_t*)(slotAddr + i * slotSize_ + c * vlFp32), byteU8, pregMain);
                }
            }
            // No LocalMemBar here: no VF load below consumes the packed bytes. Their consumer is
            // the CopyOut MTE copy, ordered by the outQ_.EnQue handoff -- the same mechanism the
            // fp16 scale scope below already relies on exclusively.
        }

        // Mode 0 writes the whole slot out: zero [packedBytes_, slotSize_) up front -- 64B aligned
        // start, exactly 32 halfs, one masked store (a tail-only store starting at byte 258 is
        // 2-byte aligned and faults on device). The fp16 scale store overwrites the first 2
        // bytes later; mode 1 never copies the pad. The mode branch lives on the scalar side
        // (review request): an if inside __VEC_SCOPE__ predicates the whole VF body, so the
        // zeroing gets its own straight-line scope; placed here (after the pack scope, before
        // the scale scope) so the VST_VST membar below keeps ordering the zero stores before
        // the scale store that overwrites slot bytes [packedBytes_, packedBytes_ + 2).
        if (!compactCorrected_) {
            __VEC_SCOPE__
            {
                RegTensor<half> zeroHalf;
                // Named non-const lvalue: this ccec's UpdateMask overload takes a non-const
                // reference, so a const or rvalue count expression does not compile.
                uint32_t tailHalfs = slotHalfs - padHalfStart;
                MaskReg pregTail = UpdateMask<half>(tailHalfs);
                Duplicate(zeroHalf, static_cast<half>(0), pregTail);
                for (uint16_t i = 0; i < tokenLoop; i++) {
                    StoreAlign((__ubuf__ half*)slotAddr + i * slotHalfs + padHalfStart, zeroHalf, pregTail);
                }
                // Store-store, not store-load: no VF load below ever reads the pad.
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_STORE>();
            }
        }

        // fp16 scale bytes from the final (mode-1 corrected) norm: vector Cast on lane 0 plus a
        // DIST_FIRST_ELEMENT_B16 store (batch_norm_grad_v3 StoreOneElement pattern).
        __VEC_SCOPE__
        {
            RegTensor<float> normF;
            RegTensor<half> normH;
            MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
            for (uint16_t i = 0; i < tokenLoop; i++) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(normF, normAddr + i * NORM_SLOT_FLOATS);
                Cast<half, float, castTraitF32ToF16Rint>(normH, normF, pregMerge);
                StoreAlign<half, StoreDist::DIST_FIRST_ELEMENT_B16>(
                    (__ubuf__ half*)(slotAddr + i * slotSize_ + packedBytes_), normH, pregMerge);
            }
        }

        inQ_.FreeTensor(in);
        outQ_.EnQue(slot);
    }

    __aicore__ inline void CopyOut(uint32_t t, uint32_t count)
    {
        LocalTensor<uint8_t> slot = outQ_.DeQue<uint8_t>();
        if (compactCorrected_) {
            for (uint32_t i = 0; i < count; ++i) {
                DataCopyParams copyParams{1, static_cast<uint16_t>(outputSlotSize_), 0, 0};
                DataCopyPad(slotGm_[static_cast<uint64_t>(t + i) * outputSlotSize_], slot[i * slotSize_], copyParams);
            }
        } else {
            DataCopy(slotGm_[static_cast<uint64_t>(t) * outputSlotSize_], slot, count * slotSize_);
        }
        outQ_.FreeTensor(slot);
    }

    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, 1> inQ_;
    TQue<QuePosition::VECOUT, 1> outQ_;
    TBuf<TPosition::VECCALC> nibBuf_;
    TBuf<TPosition::VECCALC> normBuf_;
    TBuf<TPosition::VECCALC> centBuf_;
    GlobalTensor<float> latentGm_;
    GlobalTensor<float> centGm_;
    GlobalTensor<uint8_t> slotGm_;
    uint32_t numTokens_ = 0;
    uint32_t headDim_ = 0;
    uint32_t slotSize_ = 0;
    uint32_t outputSlotSize_ = 0;
    uint32_t packedBytes_ = 0;
    uint32_t batch_ = 1;
    uint32_t tokStart_ = 0;
    uint32_t tokEnd_ = 0;
    bool compactCorrected_ = false;
    float bnd_[N_CENT] = {};
    float centVal_[N_CENT] = {};
};

} // namespace TurboQuantCompressLatentRegbase
#endif // TURBO_QUANT_COMPRESS_LATENT_REGBASE_H
