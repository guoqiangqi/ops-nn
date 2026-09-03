/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file l2_normalize_regbase_multi_seg.h
 * \brief L2Normalize multi-segment template (partition B, MODE_MULTI_SEG).
 *
 * Integrated from the successful probe_multi_seg direct-invoke result
 * (probe/probe_multi_seg/, cannsim 9 cases x 2 rounds bitwise-identical PASS;
 * PROBE_SUMMARY.md "iteration-2 integration" item), including the DAV_3510
 * accumulator 32B-alignment hard constraint discovered there
 * (issue_20260903_multi-seg-acc-alignment_01.md - all five countermeasures kept):
 *   1. accStrides/alignedAcc use the 32B-granularity padded physical layout: the
 *      innermost extent block width = AlignUp(extent, 8) fp32 slots and every outer
 *      segment A dim stride equals the inner physical block width (recursively a
 *      multiple of 8), so every merge / denominator load starts at a slot that is
 *      a multiple of 8 fp32 (= 32B) - RV_VLD/RV_VST requirement.
 *   2. AR row batches (ubFactorN) converge to multiples of 8 (batch start slots
 *      stay 32B-aligned; extents < 8 are covered by a single batch starting at 0).
 *   3. ARA column tiles (tileA0Len) converge to multiples of 8 (same reason).
 *   4. Physical padding slots [E, AlignUp(E, 8)) stay zero (Duplicate zeroes the
 *      physical width), yielding sqrt(max(0, eps)) - never part of any valid output.
 *   5. DataCopy<float, LoadDist::DIST_BRC_B32> (per-row scalar broadcast) tolerates
 *      4B alignment (sibling-grad-verified exception), no alignment handling needed.
 *
 * Two or more R segments after the dimension collapse (ARAR/ARARA...). The A axes
 * drive nested loops (compile-time template recursion - multi-axis-transform.md
 * "kernel-side execution", no runtime recursion); each R segment independently
 * takes a local AR or ARA strategy by whether A dims remain on its right. Segment
 * partials accumulate into the innermost-A0 column-vector accumulator (AR rows are
 * the single-slot degenerate form of the same column-vector layout). After all
 * segments complete: Maxs(eps) -> Sqrt (RED LINE order), broadcast, re-scan x with
 * the same nested structure for the division. Correctness first: multi scans are
 * allowed.
 *
 * dtype generalization (iteration 2): the probe was fp16-only; here every native-
 * dtype UB row stride uses the dtype's 32B block (fp32 8 / fp16 16 elements) so the
 * fp32 binary variant packs rows exactly like the hardware DataCopyPad dstStride=0
 * layout. sq / accumulator / denominator buffers stay fp32 (accumulator_dtype).
 */

#ifndef L2_NORMALIZE_REGBASE_MULTI_SEG_H
#define L2_NORMALIZE_REGBASE_MULTI_SEG_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "adv_api/reduce/reduce.h"
#include "l2_normalize_regbase_common.h"

namespace L2Normalize {
using namespace AscendC;

constexpr uint32_t MS_MAX_DIMS = 9;          // shape[9]/strides[9] capacity (DESIGN §3.3)
constexpr uint32_t MS_RA_REPEAT_LIMIT = 255; // repeatTimes <= 255 (ARA row-batch bound)
constexpr uint32_t MS_AR_ROWS_LIMIT = 65535; // AR row-direction batch bound (uint16 loop)
constexpr uint32_t MS_ACC_ALIGN_SLOTS = 8;   // fp32 slots per 32B (accumulator pad granularity)

template <typename T_X>
class MultiSeg {
public:
    __aicore__ inline MultiSeg() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const L2NormalizeReductionTilingData* tilingData)
    {
        tiling_ = tilingData;
        usedCoreNum_ = static_cast<uint32_t>(tiling_->usedCoreNum);
        coreIdx_ = GetBlockIdx();
        if (coreIdx_ >= usedCoreNum_) {
            return; // core crop: out-of-range cores touch no GM/UB data
        }
        valid_ = true;
        eps_ = tiling_->eps; // verbatim, no range validation (spec red line)
        dimCount_ = tiling_->dimCount;
        endsWithA_ = (tiling_->endsWithA != 0);
        blockFactor_ = static_cast<uint64_t>(tiling_->blockFactor);
        alignedAcc_ = tiling_->alignedAcc;
        for (uint32_t i = 0; i < MS_MAX_DIMS; i++) {
            shape_[i] = tiling_->shape[i];
            strides_[i] = tiling_->strides[i];
            accStrides_[i] = tiling_->accStrides[i];
        }
        ubFactorN_ = (tiling_->ubFactorN == 0) ? 1 : tiling_->ubFactorN;
        chunkCols_ = (tiling_->chunkCols == 0) ? 1 : tiling_->chunkCols;
        rChunkMax_ = (tiling_->rChunkMax == 0) ? 1 : tiling_->rChunkMax;
        tileA0Len_ = (tiling_->tileA0Len == 0) ? 1 : tiling_->tileA0Len;

        // This core's group range (multi-core split on the outermost retained dim0).
        uint64_t groupCount = shape_[0];
        groupStart_ = static_cast<uint64_t>(coreIdx_) * blockFactor_;
        groupEnd_ = MinT(groupStart_ + blockFactor_, groupCount);

        xGm_.SetGlobalBuffer((__gm__ T_X*)x);
        yGm_.SetGlobalBuffer((__gm__ T_X*)y);

        // Innermost 2D extent (both forms are a contiguous [rows, cols] block in GM,
        // row distance = innerCols_):
        //   endsWithR: [A0 = shape[dimCount-2], R = shape[dimCount-1]] (AR block)
        //   endsWithA: [R = shape[dimCount-2], A0 = shape[dimCount-1]] (ARA tile)
        innerRows_ = shape_[dimCount_ - 2];
        innerCols_ = shape_[dimCount_ - 1];

        // Native-dtype UB row stride granularity: the dtype's 32B block.
        const uint64_t xNumBlock = IsSameType<T_X, float>::value ? static_cast<uint64_t>(FLOAT_NUM_BLOCK) :
                                                                   static_cast<uint64_t>(HALF_NUM_BLOCK);

        // Batch parameters converge onto the actual extents (the host already solved
        // them inside the UB budget; here only clamp + 8-alignment - issue items 2/3:
        // row-batch and column-tile starts must be 8-slot multiples so accumulator
        // merges / denominator loads start 32B-aligned; extents < 8 are covered by a
        // single batch/tile whose start is 0, naturally aligned).
        if (!endsWithA_) {
            uint64_t cap = MinT(ubFactorN_, innerRows_);
            if (cap > MS_AR_ROWS_LIMIT) {
                cap = MS_AR_ROWS_LIMIT;
            }
            if (innerRows_ > MS_ACC_ALIGN_SLOTS) {
                cap = (cap / MS_ACC_ALIGN_SLOTS) * MS_ACC_ALIGN_SLOTS;
                if (cap < MS_ACC_ALIGN_SLOTS) {
                    cap = MS_ACC_ALIGN_SLOTS; // row-batch floor 8 (always within budget)
                }
            } else {
                cap = innerRows_; // single batch covers it
            }
            rowBatchCap_ = cap;
            colTileCap_ = MinT(chunkCols_, innerCols_);
            sqColsMax_ = AlignUpT(colTileCap_, static_cast<uint64_t>(FLOAT_NUM_2VL)); // AR: 2VL row stride
        } else {
            rowBatchCap_ = MinT(MinT(rChunkMax_, innerRows_), static_cast<uint64_t>(MS_RA_REPEAT_LIMIT));
            uint64_t cap = MinT(tileA0Len_, innerCols_);
            if (innerCols_ > MS_ACC_ALIGN_SLOTS) {
                cap = (cap / MS_ACC_ALIGN_SLOTS) * MS_ACC_ALIGN_SLOTS;
                if (cap < MS_ACC_ALIGN_SLOTS) {
                    cap = MS_ACC_ALIGN_SLOTS;
                }
            } else {
                cap = innerCols_; // single tile covers it
            }
            colTileCap_ = cap;
            sqColsMax_ = AlignUpT(colTileCap_, static_cast<uint64_t>(FLOAT_NUM_BLOCK)); // RA: 32B columns
        }
        xRowStrideMax_ = AlignUpT(colTileCap_, xNumBlock);

        // ---- UB buffer plan (same accounting as the host budget formula; the +VL*4B
        //      slack covers full-register loads past the last partial repeat) ----
        // inQueueX / outQueueY: [rowBatchCap_, xRowStrideMax_] native dtype, double-buffered
        uint64_t tileBytes = rowBatchCap_ * xRowStrideMax_ * sizeof(T_X) + V_LENGTH * sizeof(float);
        pipe_.InitBuffer(inQueueX_, DB_NUM, tileBytes);
        pipe_.InitBuffer(outQueueY_, DB_NUM, tileBytes);
        // sqBuf: [rowBatchCap_, sqColsMax_] fp32 (x^2 materialized; the reduce API's src)
        pipe_.InitBuffer(sqBuf_, rowBatchCap_ * sqColsMax_ * sizeof(float) + V_LENGTH * sizeof(float));
        // tmpSumBuf: AR row-scalar partials (AlignUp(rows, VL) covers the reduce store granularity)
        pipe_.InitBuffer(tmpSumBuf_,
                         (AlignUpT(rowBatchCap_, static_cast<uint64_t>(V_LENGTH)) + V_LENGTH) * sizeof(float));
        // partialBuf: RA column partial vector (alignedCols width; 1-element floor when endsWithR)
        uint64_t partialCols = endsWithA_ ? sqColsMax_ : 1;
        pipe_.InitBuffer(partialBuf_, (partialCols + V_LENGTH) * sizeof(float));
        // accBuf / denBuf: segment accumulator + denominator (innermost-A0 column vector,
        // alignedAcc physical slots - the 32B-padded layout).
        // Host FillMultiSegTiling Step 2.5 guarantees alignedAcc fits the UB budget
        // (< budget/8 ≈ 3e4), so the uint32 InitBuffer length and the int32 Duplicate
        // count below can never wrap; the guard documents the contract.
        if ((alignedAcc_ + V_LENGTH) * sizeof(float) > 0xFFFFFFFFUL || alignedAcc_ > 0x7FFFFFFFULL) {
            return; // unreachable under the host-side feasibility check; defensive only
        }
        pipe_.InitBuffer(accBuf_, (alignedAcc_ + V_LENGTH) * sizeof(float));
        pipe_.InitBuffer(denBuf_, (alignedAcc_ + V_LENGTH) * sizeof(float));
        // tmpBuf: ReduceSum explicit sharedTmpBuffer (reduce.h overload; UB LocalTensor)
        uint64_t tmpBufBytes = ComputeReduceBufSize(rowBatchCap_ * sqColsMax_);
        pipe_.InitBuffer(tmpBuf_, tmpBufBytes);
    }

    __aicore__ inline void Process()
    {
        if (!valid_) {
            return;
        }
        for (uint64_t g = groupStart_; g < groupEnd_; g++) {
            ProcessGroup(g);
        }
    }

private:
    // One group: Pass 1 segment accumulation -> denominator (RED LINE order) ->
    // Pass 2 same-structure re-scan division and write-back.
    __aicore__ inline void ProcessGroup(uint64_t groupIdx)
    {
        uint64_t base = groupIdx * strides_[0];
        LocalTensor<float> accLocal = accBuf_.Get<float>();
        Duplicate(accLocal, 0.0f, static_cast<int32_t>(alignedAcc_)); // zero incl. the padding slots
        Traverse<1, false>(base, 0);
        ComputeDenominator();
        Traverse<1, true>(base, 0);
    }

    // Nested unfold: kDim is the compile-time dim index (A/R alternating: even = A,
    // odd = R; dim0 is the group dim handled by ProcessGroup). Recursive template
    // expansion at compile time (multi-axis-transform.md), no runtime recursion.
    template <uint32_t kDim, bool kDivide>
    __aicore__ inline void Traverse(uint64_t offset, uint64_t accBase)
    {
        if (kDim + 2 >= dimCount_) { // reached the innermost-segment starting point
            if constexpr (kDivide) {
                InnermostDivide(offset, accBase);
            } else {
                InnermostAccumulate(offset, accBase);
            }
            return;
        }
        if constexpr (kDim + 1 < MS_MAX_DIMS) {
            if (kDim % 2 == 0) {
                // Inner A dim between segments: loop and fold the accumulator flat index
                // (column-vector layout).
                for (uint64_t i = 0; i < shape_[kDim]; i++) {
                    Traverse<kDim + 1, kDivide>(offset + i * strides_[kDim], accBase + i * accStrides_[kDim]);
                }
            } else {
                // Outer R segment (an A dim necessarily sits on its right): nested-loop
                // unfold; this segment's partials merge via the inner Add accumulations.
                for (uint64_t i = 0; i < shape_[kDim]; i++) {
                    Traverse<kDim + 1, kDivide>(offset + i * strides_[kDim], accBase);
                }
            }
        }
    }

    // ---------------- Pass 1: innermost-segment accumulation ----------------
    __aicore__ inline void InnermostAccumulate(uint64_t offset, uint64_t accBase)
    {
        if (!endsWithA_) {
            // AR local strategy: [A0 = innerRows_, R = innerCols_] contiguous block
            for (uint64_t rowBase = 0; rowBase < innerRows_; rowBase += rowBatchCap_) {
                uint64_t rowsB = MinT(rowBatchCap_, innerRows_ - rowBase);
                for (uint64_t colBase = 0; colBase < innerCols_; colBase += colTileCap_) {
                    uint64_t colC = MinT(colTileCap_, innerCols_ - colBase);
                    AccArBlock(offset + rowBase * innerCols_ + colBase, rowsB, colC, accBase + rowBase);
                }
            }
        } else {
            // ARA local strategy: [R = innerRows_, A0 = innerCols_] contiguous tile
            // (A0 column split + R row batching)
            for (uint64_t rowBase = 0; rowBase < innerRows_; rowBase += rowBatchCap_) {
                uint64_t rB = MinT(rowBatchCap_, innerRows_ - rowBase);
                for (uint64_t colBase = 0; colBase < innerCols_; colBase += colTileCap_) {
                    uint64_t cB = MinT(colTileCap_, innerCols_ - colBase);
                    AccAraTile(offset + rowBase * innerCols_ + colBase, rB, cB, accBase + colBase);
                }
            }
        }
    }

    __aicore__ inline void CopyInTile(uint64_t gmOffset, uint64_t rows, uint64_t cols)
    {
        LocalTensor<T_X> xLocal = inQueueX_.AllocTensor<T_X>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(rows),               // blockCount
            static_cast<uint32_t>(cols * sizeof(T_X)), // blockLen (valid bytes)
            static_cast<int64_t>(innerCols_ - cols) *
                static_cast<int64_t>(sizeof(T_X)), // srcStride (GM intra-block gap, int64 arch35 field)
            0,                                     // dstStride (UB rows land 32B-block-aligned)
            0};
        // rightPadding=true: row tails zero-filled to the 32B block, avoiding VEC_ERROR.
        DataCopyPad(xLocal, xGm_[gmOffset], copyParams, {true, 0, 0, 0});
        inQueueX_.EnQue(xLocal);
    }

    // AR local strategy (last dim R): [rowsB, colC] block square materialization +
    // Pattern::Reduce::AR row reduce -> row-scalar partials (tmpSum[0..rowsB)) merged
    // into the accumulator's corresponding slots (single-slot degenerate form).
    __aicore__ inline void AccArBlock(uint64_t gmOffset, uint64_t rowsB, uint64_t colC, uint64_t accSlotBase)
    {
        CopyInTile(gmOffset, rowsB, colC);
        LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();

        LocalTensor<float> sqLocal = sqBuf_.Get<float>();
        LocalTensor<float> tmpSumLocal = tmpSumBuf_.Get<float>();
        LocalTensor<uint8_t> tmpBufLocal = tmpBuf_.Get<uint8_t>();

        const uint64_t xNumBlock = IsSameType<T_X, float>::value ? static_cast<uint64_t>(FLOAT_NUM_BLOCK) :
                                                                   static_cast<uint64_t>(HALF_NUM_BLOCK);
        uint64_t colsAlign2VL = AlignUpT(colC, static_cast<uint64_t>(FLOAT_NUM_2VL));
        uint64_t rowStrideX = AlignUpT(colC, xNumBlock);

        // Reduce-source pre-zero: non-2VL-aligned tail lanes never pollute the sums.
        Duplicate(sqLocal, 0.0f, static_cast<int32_t>(rowsB * colsAlign2VL));

        __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ float* sqAddr = (__ubuf__ float*)sqLocal.GetPhyAddr();
        __local_mem__ float* sumAddr = (__ubuf__ float*)tmpSumLocal.GetPhyAddr();
        __local_mem__ float* accAddr = (__ubuf__ float*)accBuf_.Get<float>().GetPhyAddr();

        uint16_t repeatCount = static_cast<uint16_t>((colC + V_LENGTH - 1) / V_LENGTH);
        __VEC_SCOPE__
        {
            RegTensor<float> xReg, sqReg;
            for (uint16_t r = 0; r < static_cast<uint16_t>(rowsB); r++) {
                for (uint16_t i = 0; i < repeatCount; i++) {
                    uint32_t sreg = static_cast<uint32_t>(
                        MinT(static_cast<uint64_t>(V_LENGTH), colC - static_cast<uint64_t>(i) * V_LENGTH));
                    MaskReg maskReg = UpdateMask<float>(sreg);
                    LoadAndCast(xReg, xAddr, maskReg,
                                static_cast<uint32_t>(static_cast<uint64_t>(r) * rowStrideX +
                                                      static_cast<uint64_t>(i) * V_LENGTH));
                    Mul(sqReg, xReg, xReg, maskReg);
                    DataCopy(sqAddr + static_cast<uint32_t>(static_cast<uint64_t>(r) * colsAlign2VL +
                                                            static_cast<uint64_t>(i) * V_LENGTH),
                             sqReg, maskReg);
                }
            }
        }

        uint32_t srcShape[2] = {static_cast<uint32_t>(rowsB), static_cast<uint32_t>(colsAlign2VL)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(tmpSumLocal, sqLocal, tmpBufLocal, srcShape,
                                                                      false);

        // Segment / cross-chunk partial merge: acc[accSlotBase + c] += tmpSum[c]
        // (fixed order -> determinism). accSlotBase is a multiple of 8 slots (32B).
        __VEC_SCOPE__
        {
            RegTensor<float> accReg, sumReg;
            uint16_t vlChunks = static_cast<uint16_t>((rowsB + V_LENGTH - 1) / V_LENGTH);
            for (uint16_t ci = 0; ci < vlChunks; ci++) {
                uint64_t c = static_cast<uint64_t>(ci) * V_LENGTH;
                uint32_t n = static_cast<uint32_t>(MinT(static_cast<uint64_t>(V_LENGTH), rowsB - c));
                MaskReg maskReg = UpdateMask<float>(n); // n <= VL, named lvalue (POST_UPDATE ref param)
                DataCopy(accReg, accAddr + static_cast<uint32_t>(accSlotBase + c));
                DataCopy(sumReg, sumAddr + static_cast<uint32_t>(c));
                Add(accReg, accReg, sumReg, maskReg);
                DataCopy(accAddr + static_cast<uint32_t>(accSlotBase + c), accReg, maskReg);
            }
        }

        inQueueX_.FreeTensor(xLocal);
    }

    // ARA local strategy (last dim A): [rB, cB] tile square materialization +
    // Pattern::Reduce::RA column reduce -> partial vector merged element-wise.
    __aicore__ inline void AccAraTile(uint64_t gmOffset, uint64_t rB, uint64_t cB, uint64_t accSlotBase)
    {
        CopyInTile(gmOffset, rB, cB);
        LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();

        LocalTensor<float> sqLocal = sqBuf_.Get<float>();
        LocalTensor<float> partialLocal = partialBuf_.Get<float>();
        LocalTensor<uint8_t> tmpBufLocal = tmpBuf_.Get<uint8_t>();

        const uint64_t xNumBlock = IsSameType<T_X, float>::value ? static_cast<uint64_t>(FLOAT_NUM_BLOCK) :
                                                                   static_cast<uint64_t>(HALF_NUM_BLOCK);
        uint64_t alignedCols = AlignUpT(cB, static_cast<uint64_t>(FLOAT_NUM_BLOCK));
        uint64_t rowStrideX = AlignUpT(cB, xNumBlock);

        Duplicate(sqLocal, 0.0f, static_cast<int32_t>(rB * alignedCols));
        Duplicate(partialLocal, 0.0f, static_cast<int32_t>(alignedCols));

        __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ float* sqAddr = (__ubuf__ float*)sqLocal.GetPhyAddr();
        __local_mem__ float* partialAddr = (__ubuf__ float*)partialLocal.GetPhyAddr();
        __local_mem__ float* accAddr = (__ubuf__ float*)accBuf_.Get<float>().GetPhyAddr();

        uint16_t repeatCount = static_cast<uint16_t>((cB + V_LENGTH - 1) / V_LENGTH);
        __VEC_SCOPE__
        {
            RegTensor<float> xReg, sqReg;
            for (uint16_t r = 0; r < static_cast<uint16_t>(rB); r++) {
                for (uint16_t i = 0; i < repeatCount; i++) {
                    uint32_t sreg = static_cast<uint32_t>(
                        MinT(static_cast<uint64_t>(V_LENGTH), cB - static_cast<uint64_t>(i) * V_LENGTH));
                    MaskReg maskReg = UpdateMask<float>(sreg);
                    LoadAndCast(xReg, xAddr, maskReg,
                                static_cast<uint32_t>(static_cast<uint64_t>(r) * rowStrideX +
                                                      static_cast<uint64_t>(i) * V_LENGTH));
                    Mul(sqReg, xReg, xReg, maskReg);
                    DataCopy(sqAddr + static_cast<uint32_t>(static_cast<uint64_t>(r) * alignedCols +
                                                            static_cast<uint64_t>(i) * V_LENGTH),
                             sqReg, maskReg);
                }
            }
        }

        uint32_t srcShape[2] = {static_cast<uint32_t>(rB), static_cast<uint32_t>(alignedCols)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(partialLocal, sqLocal, tmpBufLocal, srcShape,
                                                                      false);

        // Partial-vector element-wise merge (ARA form): acc[accSlotBase + c] += partial[c],
        // c < cB. accSlotBase is a multiple of 8 slots (32B).
        __VEC_SCOPE__
        {
            RegTensor<float> accReg, sumReg;
            uint16_t vlChunks = static_cast<uint16_t>((cB + V_LENGTH - 1) / V_LENGTH);
            for (uint16_t ci = 0; ci < vlChunks; ci++) {
                uint64_t c = static_cast<uint64_t>(ci) * V_LENGTH;
                uint32_t n = static_cast<uint32_t>(MinT(static_cast<uint64_t>(V_LENGTH), cB - c));
                MaskReg maskReg = UpdateMask<float>(n); // n <= VL, named lvalue (POST_UPDATE ref param)
                DataCopy(accReg, accAddr + static_cast<uint32_t>(accSlotBase + c));
                DataCopy(sumReg, partialAddr + static_cast<uint32_t>(c));
                Add(accReg, accReg, sumReg, maskReg);
                DataCopy(accAddr + static_cast<uint32_t>(accSlotBase + c), accReg, maskReg);
            }
        }

        inQueueX_.FreeTensor(xLocal);
    }

    // ---------------- Denominator (RED LINE order: Maxs FIRST, then Sqrt) ----------------
    __aicore__ inline void ComputeDenominator()
    {
        LocalTensor<float> accLocal = accBuf_.Get<float>();
        LocalTensor<float> denLocal = denBuf_.Get<float>();
        __local_mem__ float* accAddr = (__ubuf__ float*)accLocal.GetPhyAddr();
        __local_mem__ float* denAddr = (__ubuf__ float*)denLocal.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> accReg, denReg;
            uint16_t vlChunks = static_cast<uint16_t>((alignedAcc_ + V_LENGTH - 1) / V_LENGTH);
            for (uint16_t ci = 0; ci < vlChunks; ci++) {
                uint64_t c = static_cast<uint64_t>(ci) * V_LENGTH;
                uint32_t n = static_cast<uint32_t>(MinT(static_cast<uint64_t>(V_LENGTH), alignedAcc_ - c));
                MaskReg maskReg = UpdateMask<float>(n); // n <= VL, named lvalue (POST_UPDATE ref param)
                DataCopy(accReg, accAddr + static_cast<uint32_t>(c));
                Maxs(denReg, accReg, eps_, maskReg); // (1) max(square_sum, eps): eps inside the sqrt
                Sqrt(denReg, denReg, maskReg);       // (2) sqrt after the floor (grad order forbidden)
                DataCopy(denAddr + static_cast<uint32_t>(c), denReg, maskReg);
            }
        }
    }

    // ---------------- Pass 2: same-structure re-scan + division write-back ----------------
    __aicore__ inline void InnermostDivide(uint64_t offset, uint64_t accBase)
    {
        if (!endsWithA_) {
            for (uint64_t rowBase = 0; rowBase < innerRows_; rowBase += rowBatchCap_) {
                uint64_t rowsB = MinT(rowBatchCap_, innerRows_ - rowBase);
                for (uint64_t colBase = 0; colBase < innerCols_; colBase += colTileCap_) {
                    uint64_t colC = MinT(colTileCap_, innerCols_ - colBase);
                    DivArBlock(offset + rowBase * innerCols_ + colBase, rowsB, colC, accBase + rowBase);
                }
            }
        } else {
            for (uint64_t rowBase = 0; rowBase < innerRows_; rowBase += rowBatchCap_) {
                uint64_t rB = MinT(rowBatchCap_, innerRows_ - rowBase);
                for (uint64_t colBase = 0; colBase < innerCols_; colBase += colTileCap_) {
                    uint64_t cB = MinT(colTileCap_, innerCols_ - colBase);
                    DivAraTile(offset + rowBase * innerCols_ + colBase, rB, cB, accBase + colBase);
                }
            }
        }
    }

    // AR block division: the row denominator scalar broadcasts to all lanes via
    // DIST_BRC_B32 (zero-materialization broadcast; 4B alignment tolerated - issue
    // item 5).
    __aicore__ inline void DivArBlock(uint64_t gmOffset, uint64_t rowsB, uint64_t colC, uint64_t accSlotBase)
    {
        CopyInTile(gmOffset, rowsB, colC);
        LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();
        LocalTensor<T_X> yLocal = outQueueY_.AllocTensor<T_X>();

        const uint64_t xNumBlock = IsSameType<T_X, float>::value ? static_cast<uint64_t>(FLOAT_NUM_BLOCK) :
                                                                   static_cast<uint64_t>(HALF_NUM_BLOCK);
        uint64_t rowStrideX = AlignUpT(colC, xNumBlock);
        __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
        __local_mem__ float* denAddr = (__ubuf__ float*)denBuf_.Get<float>().GetPhyAddr();

        __VEC_SCOPE__
        {
            uint16_t repeatCount = static_cast<uint16_t>((colC + V_LENGTH - 1) / V_LENGTH);
            RegTensor<float> xReg, yReg, denReg;
            for (uint16_t r = 0; r < static_cast<uint16_t>(rowsB); r++) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(denReg, denAddr + static_cast<uint32_t>(accSlotBase + r));
                for (uint16_t i = 0; i < repeatCount; i++) {
                    uint32_t sreg = static_cast<uint32_t>(
                        MinT(static_cast<uint64_t>(V_LENGTH), colC - static_cast<uint64_t>(i) * V_LENGTH));
                    MaskReg maskReg = UpdateMask<float>(sreg);
                    LoadAndCast(xReg, xAddr, maskReg,
                                static_cast<uint32_t>(static_cast<uint64_t>(r) * rowStrideX +
                                                      static_cast<uint64_t>(i) * V_LENGTH));
                    Div(yReg, xReg, denReg, maskReg);
                    StoreY(yAddr,
                           static_cast<uint32_t>(static_cast<uint64_t>(r) * rowStrideX +
                                                 static_cast<uint64_t>(i) * V_LENGTH),
                           yReg, maskReg);
                }
            }
        }

        inQueueX_.FreeTensor(xLocal);
        outQueueY_.EnQue(yLocal);
        CopyOutTile(gmOffset, rowsB, colC);
    }

    // ARA tile division: the denominator vector stays register-resident and is
    // reused per row (equivalent of the repeat form src1RepStride=0, zero broadcast
    // materialization).
    __aicore__ inline void DivAraTile(uint64_t gmOffset, uint64_t rB, uint64_t cB, uint64_t accSlotBase)
    {
        CopyInTile(gmOffset, rB, cB);
        LocalTensor<T_X> xLocal = inQueueX_.DeQue<T_X>();
        LocalTensor<T_X> yLocal = outQueueY_.AllocTensor<T_X>();

        const uint64_t xNumBlock = IsSameType<T_X, float>::value ? static_cast<uint64_t>(FLOAT_NUM_BLOCK) :
                                                                   static_cast<uint64_t>(HALF_NUM_BLOCK);
        uint64_t rowStrideX = AlignUpT(cB, xNumBlock);
        __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
        __local_mem__ float* denAddr = (__ubuf__ float*)denBuf_.Get<float>().GetPhyAddr();

        __VEC_SCOPE__
        {
            uint16_t repeatCount = static_cast<uint16_t>((cB + V_LENGTH - 1) / V_LENGTH);
            RegTensor<float> xReg, yReg, denVecReg;
            for (uint16_t i = 0; i < repeatCount; i++) {
                uint32_t n = static_cast<uint32_t>(
                    MinT(static_cast<uint64_t>(V_LENGTH), cB - static_cast<uint64_t>(i) * V_LENGTH));
                MaskReg maskReg = UpdateMask<float>(n); // n <= VL, named lvalue (POST_UPDATE ref param)
                DataCopy(denVecReg, denAddr + static_cast<uint32_t>(accSlotBase + static_cast<uint64_t>(i) * V_LENGTH));
                for (uint16_t r = 0; r < static_cast<uint16_t>(rB); r++) {
                    LoadAndCast(xReg, xAddr, maskReg,
                                static_cast<uint32_t>(static_cast<uint64_t>(r) * rowStrideX +
                                                      static_cast<uint64_t>(i) * V_LENGTH));
                    Div(yReg, xReg, denVecReg, maskReg);
                    StoreY(yAddr,
                           static_cast<uint32_t>(static_cast<uint64_t>(r) * rowStrideX +
                                                 static_cast<uint64_t>(i) * V_LENGTH),
                           yReg, maskReg);
                }
            }
        }

        inQueueX_.FreeTensor(xLocal);
        outQueueY_.EnQue(yLocal);
        CopyOutTile(gmOffset, rB, cB);
    }

    __aicore__ inline void CopyOutTile(uint64_t gmOffset, uint64_t rows, uint64_t cols)
    {
        LocalTensor<T_X> yLocal = outQueueY_.DeQue<T_X>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(rows),               // blockCount
            static_cast<uint32_t>(cols * sizeof(T_X)), // blockLen (valid bytes)
            0,                                         // srcStride (UB rows 32B-block-aligned)
            static_cast<int64_t>(innerCols_ - cols) *
                static_cast<int64_t>(sizeof(T_X)), // dstStride (GM intra-block gap, int64 arch35 field)
            0};
        DataCopyPad(yGm_[gmOffset], yLocal, copyParams);
        outQueueY_.FreeTensor(yLocal);
    }

private:
    template <typename T>
    __aicore__ inline static T MinT(T left, T right)
    {
        return (left < right ? left : right);
    }

    template <typename T>
    __aicore__ inline static T AlignUpT(T value, T align)
    {
        return (value + align - 1) / align * align;
    }

    TPipe pipe_;
    const L2NormalizeReductionTilingData* tiling_ = nullptr;
    GlobalTensor<T_X> xGm_;
    GlobalTensor<T_X> yGm_;
    TQue<QuePosition::VECIN, DB_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, DB_NUM> outQueueY_;
    TBuf<TPosition::VECCALC> sqBuf_;
    TBuf<TPosition::VECCALC> tmpSumBuf_;
    TBuf<TPosition::VECCALC> partialBuf_;
    TBuf<TPosition::VECCALC> accBuf_;
    TBuf<TPosition::VECCALC> denBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;

    bool valid_ = false;
    uint32_t usedCoreNum_ = 0;
    uint32_t coreIdx_ = 0;
    uint32_t dimCount_ = 0;
    bool endsWithA_ = false;
    uint64_t blockFactor_ = 0;
    uint64_t alignedAcc_ = 0;
    uint64_t shape_[MS_MAX_DIMS] = {0};
    uint64_t strides_[MS_MAX_DIMS] = {0};
    uint64_t accStrides_[MS_MAX_DIMS] = {0};
    uint64_t ubFactorN_ = 1;
    uint64_t chunkCols_ = 1;
    uint64_t rChunkMax_ = 1;
    uint64_t tileA0Len_ = 1;
    uint64_t groupStart_ = 0;
    uint64_t groupEnd_ = 0;
    uint64_t innerRows_ = 0;
    uint64_t innerCols_ = 0;
    uint64_t rowBatchCap_ = 1;
    uint64_t colTileCap_ = 1;
    uint64_t sqColsMax_ = 1;
    uint64_t xRowStrideMax_ = 1;
    float eps_ = 0.0f;
};
} // namespace L2Normalize
#endif // L2_NORMALIZE_REGBASE_MULTI_SEG_H
