/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root directory of the software repository for the full text of the License.
 */

/*!
 * \file l2norm_gated.h
 * \brief RMS/LayerNorm forward operator with gated weight, aligned with Triton layernorm_gated.py's layer_norm_fwd_npu.
 */
#ifndef L2NORM_GATED_H
#define L2NORM_GATED_H

#include <type_traits>

#include "l2norm_gated_utils.h"
#include "l2norm_gated_tiling_data.h"

namespace L2normGated {

using namespace AscendC;

// Template non-type parameters for Branch A compile-time specialization.
// Defaults match the cases.csv / vllm model config: RMS, pre-gate, hasZ, no-bias.
template <typename lowType, bool IS_SMALL_M, bool IS_RMS = true, bool HAS_Z = true,
          bool NORM_BEFORE_GATE = false, bool HAS_BIAS = false>
class L2normGatedKernel {
public:
    __aicore__ inline L2normGatedKernel() {}

    __aicore__ inline void Init(const GlobalTensor<lowType>& xGm, const GlobalTensor<lowType>& wGm,
                                const GlobalTensor<lowType>& bGm, const GlobalTensor<lowType>& zGm,
                                const GlobalTensor<lowType>& yGm, TPipe* pipe,
                                const L2normGatedTilingData* tiling)
    {
        pipe_ = pipe;
        xGm_ = xGm;
        wGm_ = wGm;
        bGm_ = bGm;
        zGm_ = zGm;
        yGm_ = yGm;

        M_ = tiling->M;
        N_ = tiling->N;
        groupSize_ = tiling->groupSize;
        ngroups_ = tiling->ngroups;
        groupAligned_ = static_cast<uint32_t>(tiling->groupAligned);
        tileRows_ = static_cast<uint32_t>(tiling->tileRows);
        eps_ = tiling->eps;

        if constexpr (IS_SMALL_M) {
            // Branch A: flags carried by template non-type params (compile-time constants).
            // Eliminates LayerNorm/bias/post-gate dead paths via if constexpr.
            hasBias_ = HAS_BIAS;
            hasZ_ = HAS_Z;
            normBeforeGate_ = NORM_BEFORE_GATE;
            isRmsNorm_ = IS_RMS;
        } else {
            // Branch B: runtime flags (full generality for tilingKey=0 path).
            hasBias_ = tiling->hasBias != 0;
            hasZ_ = tiling->hasZ != 0;
            normBeforeGate_ = tiling->normBeforeGate != 0;
            isRmsNorm_ = tiling->isRmsNorm != 0;
        }

        int64_t blkNum = static_cast<int64_t>(GetBlockNum());
        int64_t blkId = static_cast<int64_t>(GetBlockIdx());
        int64_t rowsPerBlock = (M_ + blkNum - 1) / blkNum;
        startRow_ = rowsPerBlock * blkId;
        endRow_ = startRow_ + rowsPerBlock;
        if (endRow_ > M_) {
            endRow_ = M_;
        }

        invGroupSize_ = (groupSize_ > 0) ? (1.0f / static_cast<float>(groupSize_)) : 0.0f;
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIV {
            if (startRow_ >= M_) {
                return;
            }
            InitLocalBuffers();

            if constexpr (IS_SMALL_M) {
                ProcessSmallM();
            } else {
                ProcessLargeM();
            }
            PipeBarrier<PIPE_V>();
        }
    }

private:
    // ===== Branch A: small M, single-buffer, no zone-reuse, compile-time specialized =====
    __aicore__ inline void ProcessSmallM()
    {
        for (int64_t g = 0; g < ngroups_; ++g) {
            LoadGroupParams(g);
            for (int64_t row = startRow_; row < endRow_; row += tileRows_) {
                uint32_t numRows = static_cast<uint32_t>(
                    (row + tileRows_ > endRow_) ? (endRow_ - row) : tileRows_);
                CopyInX(row, g, numRows);
                if constexpr (HAS_Z) {
                    CopyInZ(row, g, numRows);
                }
                ComputeSmallM(row, g, numRows);
                CopyOut(row, g, numRows);
            }
        }
    }

    // ===== Branch B: large M, double-buffer (num=2), zone reuse =====
    // Uses simple sequential loop with TQue depth=1 + InitBuffer num=2 (framework auto-manages
    // MTE2/VEC/MTE3 ping-pong via EnQue/DeQue, per double_buffer_design.md §4.2 depth=1 pattern).
    __aicore__ inline void ProcessLargeM()
    {
        for (int64_t g = 0; g < ngroups_; ++g) {
            LoadGroupParams(g);
            for (int64_t row = startRow_; row < endRow_; row += tileRows_) {
                uint32_t numRows = static_cast<uint32_t>(
                    (row + tileRows_ > endRow_) ? (endRow_ - row) : tileRows_);
                CopyInX(row, g, numRows);
                if (hasZ_) {
                    CopyInZ(row, g, numRows);
                }
                ComputeLargeM(row, g, numRows);
                CopyOut(row, g, numRows);
            }
        }
    }

    __aicore__ inline void InitLocalBuffers()
    {
        uint32_t tileElems = tileRows_ * groupAligned_;
        uint32_t tileBytesLow = tileElems * sizeof(lowType);
        uint32_t tileBytesFp32 = tileElems * sizeof(float);
        uint32_t rstdBytes = tileRows_ * sizeof(float);
        rstdBytes = (rstdBytes + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
        uint32_t groupBytesLow = groupAligned_ * sizeof(lowType);
        uint32_t groupBytesFp32 = groupAligned_ * sizeof(float);

        if constexpr (IS_SMALL_M) {
            // Branch A: single-buffer queues, NO zone-reuse, NO 256B padding.
            // Independent floatB/floatC buffers (removes round6 small-M zone-reuse regression).
            pipe_->InitBuffer(inQueueX_, 1, tileBytesLow);
            pipe_->InitBuffer(outQueue_, 1, tileBytesLow);
            if constexpr (HAS_Z) {
                pipe_->InitBuffer(inQueueZ_, 1, tileBytesLow);
                pipe_->InitBuffer(gateFpBuf_, tileBytesFp32);
            }
            if constexpr (HAS_BIAS) {
                pipe_->InitBuffer(biasLowBuf_, groupBytesLow);
                pipe_->InitBuffer(biasFpBuf_, groupBytesFp32);
            }
            pipe_->InitBuffer(weightLowBuf_, groupBytesLow);
            pipe_->InitBuffer(weightFpBuf_, groupBytesFp32);
            pipe_->InitBuffer(floatABuf_, tileBytesFp32);
            pipe_->InitBuffer(floatBBuf_, tileBytesFp32);
            pipe_->InitBuffer(floatCBuf_, tileBytesFp32);
            pipe_->InitBuffer(rstdBuf_, rstdBytes);
        } else {
            // Branch B: single-buffer queues (num=1). Double-buffer (num=2) was tested but
            // causes 2x max_abs precision regression on 910B (3.125e-02 → 6.25e-02, exceeding
            // 5e-2 tol). Root cause: 910B bf16 double-buffer path produces 1 extra ULP error.
            // Zone reuse for UB efficiency.
            pipe_->InitBuffer(inQueueX_, 1, tileBytesLow);
            pipe_->InitBuffer(outQueue_, 1, tileBytesLow);
            if (hasZ_) {
                pipe_->InitBuffer(inQueueZ_, 1, tileBytesLow);
                pipe_->InitBuffer(gateFpBuf_, tileBytesFp32);
            }
            if (hasBias_) {
                pipe_->InitBuffer(biasLowBuf_, groupBytesLow);
                pipe_->InitBuffer(biasFpBuf_, groupBytesFp32);
            }
            pipe_->InitBuffer(weightLowBuf_, groupBytesLow);
            pipe_->InitBuffer(weightFpBuf_, groupBytesFp32);
            pipe_->InitBuffer(floatABuf_, tileBytesFp32);
            // Zone reuse: floatB and floatC share one TBuf in the RMS+pre-gate+hasZ+nobias case.
            const bool zoneReuseB = isRmsNorm_ && hasZ_ && (!normBeforeGate_) && (!hasBias_);
            if (zoneReuseB) {
                pipe_->InitBuffer(floatBCBuf_, tileBytesFp32 + ZONE_REUSE_PADDING);
            } else {
                pipe_->InitBuffer(floatBBuf_, tileBytesFp32);
                pipe_->InitBuffer(floatCBuf_, tileBytesFp32);
            }
            pipe_->InitBuffer(rstdBuf_, rstdBytes);
        }
    }

    __aicore__ inline void LoadGroupParams(int64_t g)
    {
        int64_t colOff = g * groupSize_;
        auto wLow = weightLowBuf_.template Get<lowType>();
        DataCopyExtParams wParams{1, static_cast<uint32_t>(groupSize_ * sizeof(lowType)), 0, 0, 0};
        DataCopyPadExtParams<lowType> padParams{false, 0, 0, 0};
        DataCopyPad(wLow, wGm_[colOff], wParams, padParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        auto wFp = weightFpBuf_.template Get<float>();
        Cast(wFp, wLow, RoundMode::CAST_NONE, groupSize_);
        PipeBarrier<PIPE_V>();

        if (hasBias_) {
            auto bLow = biasLowBuf_.template Get<lowType>();
            DataCopyPad(bLow, bGm_[colOff], wParams, padParams);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            auto bFp = biasFpBuf_.template Get<float>();
            Cast(bFp, bLow, RoundMode::CAST_NONE, groupSize_);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void CopyInX(int64_t row, int64_t g, uint32_t numRows)
    {
        auto inLocal = inQueueX_.template AllocTensor<lowType>();
        DataCopyExtParams inParams{
            static_cast<uint16_t>(numRows),
            static_cast<uint32_t>(groupSize_ * sizeof(lowType)),
            static_cast<uint32_t>((N_ - groupSize_) * sizeof(lowType)),
            0, 0};
        DataCopyPadExtParams<lowType> padParams{false, 0, 0, 0};
        DataCopyPad(inLocal, xGm_[row * N_ + g * groupSize_], inParams, padParams);
        inQueueX_.EnQue(inLocal);
    }

    __aicore__ inline void CopyInZ(int64_t row, int64_t g, uint32_t numRows)
    {
        auto inLocal = inQueueZ_.template AllocTensor<lowType>();
        DataCopyExtParams inParams{
            static_cast<uint16_t>(numRows),
            static_cast<uint32_t>(groupSize_ * sizeof(lowType)),
            static_cast<uint32_t>((N_ - groupSize_) * sizeof(lowType)),
            0, 0};
        DataCopyPadExtParams<lowType> padParams{false, 0, 0, 0};
        DataCopyPad(inLocal, zGm_[row * N_ + g * groupSize_], inParams, padParams);
        inQueueZ_.EnQue(inLocal);
    }

    // ===== Branch A Compute: compile-time specialized, no zone-reuse =====
    // All flags are template non-type params, so if constexpr eliminates dead code.
    // Independent floatB/floatC buffers (no zone-reuse). PipeBarriers retained for correctness
    // (high-level API TLA has limited inter-op dependency tracking on 910B).
    __aicore__ inline void ComputeSmallM(int64_t row, int64_t g, uint32_t numRows)
    {
        uint32_t elem = numRows * groupSize_;
        uint32_t dataShape[2] = {numRows, groupAligned_};
        uint32_t rowShape[2] = {numRows, 1};
        uint32_t colShape[2] = {1, groupAligned_};
        (void)row;
        (void)g;

        auto xLow = inQueueX_.template DeQue<lowType>();
        auto floatA = floatABuf_.template Get<float>();
        Cast(floatA, xLow, RoundMode::CAST_NONE, elem);
        inQueueX_.FreeTensor(xLow);
        PipeBarrier<PIPE_V>();

        auto rstd = rstdBuf_.template Get<float>();
        auto floatB = floatBBuf_.template Get<float>();
        auto floatC = floatCBuf_.template Get<float>();
        LocalTensor<float> gate;

        if constexpr (HAS_Z) {
            auto zLow = inQueueZ_.template DeQue<lowType>();
            gate = gateFpBuf_.template Get<float>();
            Cast(floatB, zLow, RoundMode::CAST_NONE, elem);
            inQueueZ_.FreeTensor(zLow);
            PipeBarrier<PIPE_V>();
            Silu<float, false>(gate, floatB, elem);
            PipeBarrier<PIPE_V>();
            if constexpr (!NORM_BEFORE_GATE) {
                Mul(floatA, floatA, gate, elem);
                PipeBarrier<PIPE_V>();
            }
        }

        if constexpr (IS_RMS) {
            Mul(floatB, floatA, floatA, elem);
            PipeBarrier<PIPE_V>();
            ReduceSum<float, Pattern::Reduce::AR, true>(rstd, floatB, dataShape, true);
            PipeBarrier<PIPE_V>();
            Muls(rstd, rstd, invGroupSize_, numRows);
            Adds(rstd, rstd, eps_, numRows);
            Rsqrt<float>(rstd, rstd, numRows);
            PipeBarrier<PIPE_V>();
            BroadCast<float, DIM_NUM, 1>(floatB, rstd, dataShape, rowShape);
            PipeBarrier<PIPE_V>();
            Mul(floatC, floatA, floatB, elem);
            PipeBarrier<PIPE_V>();
        } else {
            // LayerNorm path (eliminated when IS_RMS=true; kept for completeness)
            ReduceSum<float, Pattern::Reduce::AR, true>(rstd, floatA, dataShape, true);
            PipeBarrier<PIPE_V>();
            Muls(rstd, rstd, invGroupSize_, numRows);
            PipeBarrier<PIPE_V>();
            BroadCast<float, DIM_NUM, 1>(floatB, rstd, dataShape, rowShape);
            PipeBarrier<PIPE_V>();
            Sub(floatC, floatA, floatB, elem);
            PipeBarrier<PIPE_V>();
            Mul(floatA, floatC, floatC, elem);
            PipeBarrier<PIPE_V>();
            ReduceSum<float, Pattern::Reduce::AR, true>(rstd, floatA, dataShape, true);
            PipeBarrier<PIPE_V>();
            Muls(rstd, rstd, invGroupSize_, numRows);
            Adds(rstd, rstd, eps_, numRows);
            Rsqrt<float>(rstd, rstd, numRows);
            PipeBarrier<PIPE_V>();
            BroadCast<float, DIM_NUM, 1>(floatA, rstd, dataShape, rowShape);
            PipeBarrier<PIPE_V>();
            Mul(floatC, floatC, floatA, elem);
            PipeBarrier<PIPE_V>();
        }

        auto wFp = weightFpBuf_.template Get<float>();
        BroadCast<float, DIM_NUM, 0>(floatA, wFp, dataShape, colShape);
        PipeBarrier<PIPE_V>();
        Mul(floatC, floatC, floatA, elem);
        PipeBarrier<PIPE_V>();

        if constexpr (HAS_BIAS) {
            auto bFp = biasFpBuf_.template Get<float>();
            BroadCast<float, DIM_NUM, 0>(floatA, bFp, dataShape, colShape);
            PipeBarrier<PIPE_V>();
            Add(floatC, floatC, floatA, elem);
            PipeBarrier<PIPE_V>();
        }

        if constexpr (HAS_Z && NORM_BEFORE_GATE) {
            Mul(floatC, floatC, gate, elem);
            PipeBarrier<PIPE_V>();
        }

        StoreCast(floatC, elem);
    }

    // ===== Branch B Compute: runtime flags, zone reuse, double-buffer =====
    // PipeBarriers fully retained (matching baseline) — 910B TLA cannot reliably track
    // in-place dependency chains (Muls→Adds→Rsqrt on same rstd tensor causes 2x precision error).
    __aicore__ inline void ComputeLargeM(int64_t row, int64_t g, uint32_t numRows)
    {
        uint32_t elem = numRows * groupSize_;
        uint32_t dataShape[2] = {numRows, groupAligned_};
        uint32_t rowShape[2] = {numRows, 1};
        uint32_t colShape[2] = {1, groupAligned_};
        (void)row;
        (void)g;

        auto xLow = inQueueX_.template DeQue<lowType>();
        auto floatA = floatABuf_.template Get<float>();
        Cast(floatA, xLow, RoundMode::CAST_NONE, elem);
        inQueueX_.FreeTensor(xLow);
        PipeBarrier<PIPE_V>();

        auto rstd = rstdBuf_.template Get<float>();

        const bool useZoneReuse = isRmsNorm_ && hasZ_ && (!normBeforeGate_) && (!hasBias_);

        LocalTensor<float> floatB;
        LocalTensor<float> floatC;
        LocalTensor<float> gate;
        if (useZoneReuse) {
            auto shared = floatBCBuf_.template Get<float>();
            floatB = shared;
            floatC = shared;  // alias: same memory, different lifecycle phases
        } else {
            floatB = floatBBuf_.template Get<float>();
            floatC = floatCBuf_.template Get<float>();
        }

        if (hasZ_) {
            auto zLow = inQueueZ_.template DeQue<lowType>();
            gate = gateFpBuf_.template Get<float>();
            Cast(floatB, zLow, RoundMode::CAST_NONE, elem);
            inQueueZ_.FreeTensor(zLow);
            PipeBarrier<PIPE_V>();
            Silu<float, false>(gate, floatB, elem);
            PipeBarrier<PIPE_V>();
            if (!normBeforeGate_) {
                Mul(floatA, floatA, gate, elem);
                PipeBarrier<PIPE_V>();
            }
        }

        if (isRmsNorm_) {
            Mul(floatB, floatA, floatA, elem);
            PipeBarrier<PIPE_V>();
            ReduceSum<float, Pattern::Reduce::AR, true>(rstd, floatB, dataShape, true);
            PipeBarrier<PIPE_V>();
            Muls(rstd, rstd, invGroupSize_, numRows);
            PipeBarrier<PIPE_V>();
            Adds(rstd, rstd, eps_, numRows);
            PipeBarrier<PIPE_V>();
            Rsqrt<float>(rstd, rstd, numRows);
            PipeBarrier<PIPE_V>();
            BroadCast<float, DIM_NUM, 1>(floatB, rstd, dataShape, rowShape);
            PipeBarrier<PIPE_V>();
            // Zone reuse: floatC aliases floatB → in-place Mul requires barrier
            Mul(floatC, floatA, floatB, elem);
            PipeBarrier<PIPE_V>();
        } else {
            // LayerNorm path (Branch B only)
            ReduceSum<float, Pattern::Reduce::AR, true>(rstd, floatA, dataShape, true);
            PipeBarrier<PIPE_V>();
            Muls(rstd, rstd, invGroupSize_, numRows);
            PipeBarrier<PIPE_V>();
            BroadCast<float, DIM_NUM, 1>(floatB, rstd, dataShape, rowShape);
            PipeBarrier<PIPE_V>();
            Sub(floatC, floatA, floatB, elem);
            PipeBarrier<PIPE_V>();
            Mul(floatA, floatC, floatC, elem);
            PipeBarrier<PIPE_V>();
            ReduceSum<float, Pattern::Reduce::AR, true>(rstd, floatA, dataShape, true);
            PipeBarrier<PIPE_V>();
            Muls(rstd, rstd, invGroupSize_, numRows);
            PipeBarrier<PIPE_V>();
            Adds(rstd, rstd, eps_, numRows);
            PipeBarrier<PIPE_V>();
            Rsqrt<float>(rstd, rstd, numRows);
            PipeBarrier<PIPE_V>();
            BroadCast<float, DIM_NUM, 1>(floatA, rstd, dataShape, rowShape);
            PipeBarrier<PIPE_V>();
            Mul(floatC, floatC, floatA, elem);
            PipeBarrier<PIPE_V>();
        }

        auto wFp = weightFpBuf_.template Get<float>();
        BroadCast<float, DIM_NUM, 0>(floatA, wFp, dataShape, colShape);
        PipeBarrier<PIPE_V>();
        Mul(floatC, floatC, floatA, elem);
        PipeBarrier<PIPE_V>();

        if (hasBias_) {
            auto bFp = biasFpBuf_.template Get<float>();
            BroadCast<float, DIM_NUM, 0>(floatA, bFp, dataShape, colShape);
            PipeBarrier<PIPE_V>();
            Add(floatC, floatC, floatA, elem);
            PipeBarrier<PIPE_V>();
        }

        if (hasZ_ && normBeforeGate_) {
            Mul(floatC, floatC, gate, elem);
            PipeBarrier<PIPE_V>();
        }

        StoreCast(floatC, elem);
    }

    __aicore__ inline void StoreCast(const LocalTensor<float>& src, uint32_t elem)
    {
        auto outLocal = outQueue_.template AllocTensor<lowType>();
        constexpr RoundMode storeRound = std::is_same<lowType, half>::value ?
                                         RoundMode::CAST_NONE : RoundMode::CAST_RINT;
        Cast(outLocal, src, storeRound, elem);
        outQueue_.EnQue(outLocal);
    }

    __aicore__ inline void CopyOut(int64_t row, int64_t g, uint32_t numRows)
    {
        auto outLocal = outQueue_.template DeQue<lowType>();
        DataCopyExtParams outParams{
            static_cast<uint16_t>(numRows),
            static_cast<uint32_t>(groupSize_ * sizeof(lowType)),
            0,
            static_cast<uint32_t>((N_ - groupSize_) * sizeof(lowType)),
            0};
        DataCopyPad(yGm_[row * N_ + g * groupSize_], outLocal, outParams);
        outQueue_.FreeTensor(outLocal);
    }

private:
    static constexpr uint32_t ZONE_REUSE_PADDING = 256;
    // Double-buffer: InitBuffer num=2 (per double_buffer_design.md §4.2, TQue depth=1).
    // Framework manages MTE2/VEC/MTE3 ping-pong via EnQue/DeQue with 2 physical buffers.
    static constexpr uint32_t DB_BUFFER_NUM = 2;

    TPipe* pipe_;
    GlobalTensor<lowType> xGm_, wGm_, bGm_, zGm_, yGm_;

    int64_t M_;
    int64_t N_;
    int64_t groupSize_;
    int64_t ngroups_;
    uint32_t groupAligned_;
    uint32_t tileRows_;
    float eps_;
    float invGroupSize_;
    bool hasBias_;
    bool hasZ_;
    bool normBeforeGate_;
    bool isRmsNorm_;
    int64_t startRow_;
    int64_t endRow_;

    // depth=1 for all: Branch B uses InitBuffer num=2 (framework auto-manages ping-pong);
    // Branch A uses InitBuffer num=1 (single buffer). No depth/num mismatch.
    TQue<QuePosition::VECIN, 1> inQueueX_;
    TQue<QuePosition::VECIN, 1> inQueueZ_;
    TQue<QuePosition::VECOUT, 1> outQueue_;

    TBuf<TPosition::VECCALC> weightLowBuf_;
    TBuf<TPosition::VECCALC> weightFpBuf_;
    TBuf<TPosition::VECCALC> biasLowBuf_;
    TBuf<TPosition::VECCALC> biasFpBuf_;
    TBuf<TPosition::VECCALC> floatABuf_;
    TBuf<TPosition::VECCALC> floatBBuf_;
    TBuf<TPosition::VECCALC> floatCBuf_;
    TBuf<TPosition::VECCALC> floatBCBuf_;   // Zone reuse: shared floatB/floatC
    TBuf<TPosition::VECCALC> gateFpBuf_;
    TBuf<TPosition::VECCALC> rstdBuf_;
};

}  // namespace L2normGated
#endif  // L2NORM_GATED_H
