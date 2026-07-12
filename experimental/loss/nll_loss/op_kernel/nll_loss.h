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
 * \file nll_loss.h
 * \brief NLLLoss kernel implementation (ascend910b / DAV_2201 / Ascend C MemBase)
 *
 * Algorithm (per sample n): t = target[n]
 *   t == ignore_index -> loss_n = 0, w_n = 0
 *   else              -> w_n = isWeightPresent ? weight[t] : 1 ; loss_n = -w_n * x[n, t]
 * reduction:
 *   none -> y[n] = loss_n ; total_weight = 0 (aclnn does not consume tw for none)
 *   sum  -> y = sum_n loss_n ; total_weight = sum_n w_n
 *   mean -> y = (sum_n w_n == 0) ? 0 : sum_n loss_n / sum_n w_n ; total_weight = sum_n w_n
 * Split dimension is N (samples).
 *
 * Gather strategy (perf iteration 1): the previous kernel read x[n,t]/weight[t]/target[n] with
 * per-sample scalar GetValue GM reads, which msprof showed to be ~95% scalar-pipe-bound while the
 * MTE2 and vector pipes sat idle. The vectorised path below instead stages the target tile and the
 * [tile, C] x rows into UB with bulk MTE2 DataCopyPad, then gathers x[i,t_i] and weight[t_i] with
 * the AscendC Gather intrinsic and reduces / stores with the vector pipe. A scalar fallback
 * (ComputeSample loop) is retained for pathological C that cannot stage even a small tile in UB.
 */
#ifndef NLL_LOSS_H
#define NLL_LOSS_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "nll_loss_tiling_data.h"
#include "nll_loss_tiling_key.h"

namespace NsNLLLoss {

using namespace AscendC;

constexpr uint32_t NLL_REDUCTION_NONE = 0;
constexpr uint32_t NLL_REDUCTION_MEAN = 1;
constexpr uint32_t NLL_REDUCTION_SUM = 2;
// One cache line worth of float slots; slot 0 = loss sum, slot 1 = weight sum.
constexpr int32_t NLL_SLOT_STRIDE = 16;
// Byte stride of a float element (Gather offsets index float UB buffers). Kept as a float literal
// because scalar casts between unsigned integers and float are rejected by the aicore compiler.
constexpr float NLL_FLOAT_BYTES = 4.0f;

// bfloat16 -> float32 is an exact widening: fp32 keeps the bf16 pattern in its high 16 bits.
// Doing the conversion with integer ops avoids scalar bf16 cast instructions, which the
// DAV_2201 backend does not support in the scalar unit. Used only by the scalar fallback path.
__aicore__ inline float Bf16BitsToFloat(uint16_t bits)
{
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.u = static_cast<uint32_t>(bits) << 16;
    return cvt.f;
}

template <typename T, typename TIdx, uint32_t schMode>
class NLLLoss {
public:
    __aicore__ inline NLLLoss(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR target, GM_ADDR weight, GM_ADDR y, GM_ADDR totalWeight,
                                GM_ADDR workspace, const NLLLossTilingData* tilingData);
    __aicore__ inline void Process();

private:
    // ---- shared finalize (cross-core reduction + scalar output write) ----
    __aicore__ inline void Finalize(float lossSum, float twSum);
    __aicore__ inline void WriteScalarOutputs(float gLoss, float gTw);
    __aicore__ inline void WriteScalarToGm(const GlobalTensor<T>& gm, float val);

    // ---- vectorised batch-gather path ----
    __aicore__ inline void InitVector();
    __aicore__ inline void ProcessVector(float& lossSum, float& twSum);
    __aicore__ inline void ProcessTileVec(uint64_t n0, uint32_t len, float& lossSum, float& twSum);

    // ---- scalar fallback path (pathological C) ----
    __aicore__ inline void ComputeSample(uint64_t n, float& loss, float& w);
    __aicore__ inline void ProcessNone(float& lossSum, float& twSum);
    __aicore__ inline void ProcessReduce(float& lossSum, float& twSum);

private:
    TPipe pipe;

    GlobalTensor<T> xGm;
    GlobalTensor<T> weightGm;
    GlobalTensor<uint16_t> xBitsGm;      // scalar fallback bf16 read
    GlobalTensor<uint16_t> weightBitsGm; // scalar fallback bf16 read
    GlobalTensor<TIdx> targetGm;
    GlobalTensor<T> yGm;
    GlobalTensor<T> twGm;
    GlobalTensor<float> workGm;

    // vectorised-path UB tensors
    TBuf<TPosition::VECCALC> tgtRawBuf;    // target tile (TIdx)
    TBuf<TPosition::VECCALC> tgtFBuf;      // target as float
    TBuf<TPosition::VECCALC> keepBuf;      // ignore-keep multiplier (1.0 keep, 0.0 ignore)
    TBuf<TPosition::VECCALC> idxBuf;       // target clamped to [0, C-1] (float)
    TBuf<TPosition::VECCALC> scratchBuf;   // float offset scratch
    TBuf<TPosition::VECCALC> offBuf;       // int32 byte offsets (reinterpret to uint32 for Gather)
    TBuf<TPosition::VECCALC> baseIdxBuf;   // [0, C, 2C, ...] element bases (float)
    TBuf<TPosition::VECCALC> xRowsFBuf;    // staged [tile, C] x rows (float)
    TBuf<TPosition::VECCALC> xRowsTBuf;    // staged [tile, C] x rows raw (bf16 load)
    TBuf<TPosition::VECCALC> xGathBuf;     // gathered x[i, t_i]
    TBuf<TPosition::VECCALC> wGathBuf;     // gathered weight[t_i]
    TBuf<TPosition::VECCALC> lossBuf;      // per-sample loss (float)
    TBuf<TPosition::VECCALC> wEffBuf;      // per-sample effective weight (float)
    TBuf<TPosition::VECCALC> reduceTmpBuf; // ReduceSum work buffer
    TBuf<TPosition::VECCALC> redDstBuf;    // ReduceSum result
    TBuf<TPosition::VECCALC> yCastBuf;     // T-cast staging for reduction=none output
    TBuf<TPosition::VECCALC> wRowFBuf;     // preloaded weight[0:C] (float)
    TBuf<TPosition::VECCALC> wRowTBuf;     // preloaded weight raw (bf16 load)

    // scalar fallback UB tensors
    TBuf<TPosition::VECCALC> yFloatBuf;
    TBuf<TPosition::VECCALC> scalarBuf;
    TBuf<TPosition::VECCALC> scalarCastBuf;

    uint32_t blockIdx_{0};
    uint64_t sampleNum_{0};
    uint64_t classNum_{0};
    uint32_t reduction_{0};
    uint32_t isWeightPresent_{0};
    int64_t ignoreIndex_{0};
    uint64_t nStart_{0};
    uint64_t coreSampleNum_{0};
    uint32_t tileSampleNum_{0};
    uint32_t useVectorPath_{0};
};

template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::Init(GM_ADDR x, GM_ADDR target, GM_ADDR weight, GM_ADDR y,
                                                       GM_ADDR totalWeight, GM_ADDR workspace,
                                                       const NLLLossTilingData* tilingData)
{
    this->blockIdx_ = AscendC::GetBlockIdx();
    this->sampleNum_ = tilingData->sampleNum;
    this->classNum_ = tilingData->classNum;
    this->reduction_ = tilingData->reduction;
    this->isWeightPresent_ = tilingData->isWeightPresent;
    this->ignoreIndex_ = tilingData->ignoreIndex;
    this->tileSampleNum_ = tilingData->tileSampleNum;
    this->useVectorPath_ = tilingData->useVectorPath;

    uint32_t bigCoreNum = tilingData->bigCoreNum;
    uint64_t bigCoreSampleNum = tilingData->bigCoreSampleNum;
    uint64_t smallCoreSampleNum = tilingData->smallCoreSampleNum;
    if (this->blockIdx_ < bigCoreNum) {
        this->coreSampleNum_ = bigCoreSampleNum;
        this->nStart_ = static_cast<uint64_t>(this->blockIdx_) * bigCoreSampleNum;
    } else {
        this->coreSampleNum_ = smallCoreSampleNum;
        this->nStart_ = static_cast<uint64_t>(bigCoreNum) * bigCoreSampleNum +
                        static_cast<uint64_t>(this->blockIdx_ - bigCoreNum) * smallCoreSampleNum;
    }
    // Guard against out-of-range cores (should not happen because coreNum <= N).
    if (this->nStart_ >= this->sampleNum_) {
        this->coreSampleNum_ = 0;
    } else if (this->nStart_ + this->coreSampleNum_ > this->sampleNum_) {
        this->coreSampleNum_ = this->sampleNum_ - this->nStart_;
    }

    // x / weight GM. The vectorised path reads x/weight as T and widens with Cast; the scalar
    // fallback reads bf16 through the uint16 alias (DAV_2201 scalar cannot cast bf16).
    if (this->useVectorPath_ != 0) {
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        if (this->isWeightPresent_ != 0) {
            weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weight));
        }
    } else {
        if constexpr (std::is_same_v<T, float>) {
            xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
            if (this->isWeightPresent_ != 0) {
                weightGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weight));
            }
        } else {
            xBitsGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(x));
            if (this->isWeightPresent_ != 0) {
                weightBitsGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(weight));
            }
        }
    }
    targetGm.SetGlobalBuffer(reinterpret_cast<__gm__ TIdx*>(target));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));
    twGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(totalWeight));

    if constexpr (schMode == NLL_LOSS_TPL_SCH_MODE_1) {
        // Reach the user workspace region (past the ~16MB system/KFC reserve, RESERVED_WORKSPACE).
        // The cross-core reduction slot lives here; using the raw workspace offset 0 would land the
        // slot inside the SyncAll/KFC system region. The tiling reserves one cache line of user
        // workspace for exactly these NLL_SLOT_STRIDE floats (see nll_loss_tiling.cpp).
        GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);
        workGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(usrWorkspace), NLL_SLOT_STRIDE);
        if (this->blockIdx_ == 0) {
            AscendC::InitGlobalMemory(workGm, static_cast<uint32_t>(NLL_SLOT_STRIDE), 0.0f);
        }
        AscendC::SyncAll<true>();
    }

    // scalar staging (cross-core atomic add tmp + scalar output write) -- needed by both paths.
    pipe.InitBuffer(scalarBuf, NLL_SLOT_STRIDE * sizeof(float));
    pipe.InitBuffer(scalarCastBuf, NLL_SLOT_STRIDE * sizeof(T));

    if (this->useVectorPath_ != 0) {
        InitVector();
    } else if (this->reduction_ == NLL_REDUCTION_NONE) {
        pipe.InitBuffer(yFloatBuf, this->tileSampleNum_ * sizeof(float));
        pipe.InitBuffer(yCastBuf, this->tileSampleNum_ * sizeof(T));
    }
}

// ----------------------------------------------------------------------------------------------
// Vectorised batch-gather path
// ----------------------------------------------------------------------------------------------
template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::InitVector()
{
    uint32_t tile = this->tileSampleNum_;
    uint32_t c = static_cast<uint32_t>(this->classNum_);
    pipe.InitBuffer(tgtRawBuf, tile * sizeof(TIdx));
    pipe.InitBuffer(tgtFBuf, tile * sizeof(float));
    pipe.InitBuffer(keepBuf, tile * sizeof(float));
    pipe.InitBuffer(idxBuf, tile * sizeof(float));
    pipe.InitBuffer(scratchBuf, tile * sizeof(float));
    pipe.InitBuffer(offBuf, tile * sizeof(int32_t));
    pipe.InitBuffer(baseIdxBuf, tile * sizeof(float));
    pipe.InitBuffer(xRowsFBuf, static_cast<uint32_t>(tile * c) * sizeof(float));
    if constexpr (!std::is_same_v<T, float>) {
        pipe.InitBuffer(xRowsTBuf, static_cast<uint32_t>(tile * c) * sizeof(T));
    }
    pipe.InitBuffer(xGathBuf, tile * sizeof(float));
    pipe.InitBuffer(wGathBuf, tile * sizeof(float));
    pipe.InitBuffer(lossBuf, tile * sizeof(float));
    pipe.InitBuffer(wEffBuf, tile * sizeof(float));
    pipe.InitBuffer(reduceTmpBuf, tile * sizeof(float));
    pipe.InitBuffer(redDstBuf, NLL_SLOT_STRIDE * sizeof(float));
    if (this->reduction_ == NLL_REDUCTION_NONE) {
        if constexpr (!std::is_same_v<T, float>) {
            pipe.InitBuffer(yCastBuf, tile * sizeof(T));
        }
    }

    // Preload weight[0:C] into UB as float (once). Absent weight -> constant 1.0 filled per tile.
    uint32_t alignedC = ((c + 63) / 64) * 64;
    pipe.InitBuffer(wRowFBuf, alignedC * sizeof(float));
    LocalTensor<float> wRowF = wRowFBuf.Get<float>();
    if (this->isWeightPresent_ != 0) {
        AscendC::DataCopyExtParams wp{1, static_cast<uint32_t>(c * sizeof(T)), 0, 0, 0};
        if constexpr (std::is_same_v<T, float>) {
            AscendC::DataCopyPadExtParams<T> pad{true, 0, 0, 0.0f};
            AscendC::DataCopyPad(wRowF, weightGm, wp, pad);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else {
            pipe.InitBuffer(wRowTBuf, alignedC * sizeof(T));
            LocalTensor<T> wRowT = wRowTBuf.Get<T>();
            AscendC::DataCopyPadExtParams<T> pad{true, 0, 0, static_cast<T>(0)};
            AscendC::DataCopyPad(wRowT, weightGm, wp, pad);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(wRowF, wRowT, AscendC::RoundMode::CAST_NONE, c);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    // base offsets [0, C, 2C, ...] in element units (float, exact for these magnitudes).
    // Route classNum through a signed int before the float cast (unsigned->float is rejected by aicore).
    float cF = static_cast<float>(static_cast<int32_t>(this->classNum_));
    LocalTensor<float> baseIdx = baseIdxBuf.Get<float>();
    AscendC::ArithProgression<float>(baseIdx, 0.0f, cF, static_cast<int32_t>(tile));
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::ProcessVector(float& lossSum, float& twSum)
{
    uint64_t remaining = this->coreSampleNum_;
    uint64_t off = 0;
    while (remaining > 0) {
        uint32_t len = (remaining < this->tileSampleNum_) ? static_cast<uint32_t>(remaining) : this->tileSampleNum_;
        ProcessTileVec(this->nStart_ + off, len, lossSum, twSum);
        off += len;
        remaining -= len;
    }
}

template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::ProcessTileVec(uint64_t n0, uint32_t len, float& lossSum,
                                                                 float& twSum)
{
    uint32_t c = static_cast<uint32_t>(this->classNum_);
    // Signed int for the float cast: aicore rejects direct unsigned-integer <-> float scalar casts.
    int32_t cInt = static_cast<int32_t>(this->classNum_);

    LocalTensor<TIdx> tgtRaw = tgtRawBuf.Get<TIdx>();
    LocalTensor<float> tgtF = tgtFBuf.Get<float>();
    LocalTensor<float> idx = idxBuf.Get<float>();
    LocalTensor<float> scratch = scratchBuf.Get<float>();
    LocalTensor<int32_t> off = offBuf.Get<int32_t>();
    LocalTensor<float> baseIdx = baseIdxBuf.Get<float>();
    LocalTensor<float> keep = keepBuf.Get<float>(); // ignore-keep multiplier: 1.0 keep, 0.0 ignore
    LocalTensor<float> xRowsF = xRowsFBuf.Get<float>();
    LocalTensor<float> xGath = xGathBuf.Get<float>();
    LocalTensor<float> wGath = wGathBuf.Get<float>();
    LocalTensor<float> loss = lossBuf.Get<float>();
    LocalTensor<float> wRowF = wRowFBuf.Get<float>();

    // 1) stage target tile and x rows [len, C] into UB (bulk MTE2).
    AscendC::DataCopyExtParams tp{1, static_cast<uint32_t>(len * sizeof(TIdx)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<TIdx> tpad{true, 0, 0, static_cast<TIdx>(0)};
    AscendC::DataCopyPad(tgtRaw, targetGm[n0], tp, tpad);

    AscendC::DataCopyExtParams xp{1, static_cast<uint32_t>(len * c * sizeof(T)), 0, 0, 0};
    if constexpr (std::is_same_v<T, float>) {
        AscendC::DataCopyPadExtParams<T> xpad{true, 0, 0, 0.0f};
        AscendC::DataCopyPad(xRowsF, xGm[n0 * c], xp, xpad);
    } else {
        LocalTensor<T> xRowsT = xRowsTBuf.Get<T>();
        AscendC::DataCopyPadExtParams<T> xpad{true, 0, 0, static_cast<T>(0)};
        AscendC::DataCopyPad(xRowsT, xGm[n0 * c], xp, xpad);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(xRowsF, xRowsT, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(len * c));
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    // 2) target -> float; clamp gather index to [0, C-1]; build ignore-keep multiplier.
    AscendC::Cast(tgtF, tgtRaw, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(len));
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Mins(idx, tgtF, static_cast<float>(cInt - 1), static_cast<int32_t>(len));
    AscendC::Maxs(idx, idx, 0.0f, static_cast<int32_t>(len));
    // keep = min(|target - ignore|, 1) -> exactly 0.0 when target==ignore, else 1.0. target/ignore are
    // exact small integers in float, so the difference is exact and |diff| is either 0 or >= 1. This
    // avoids the deprecated CompareScalar/Select bitmask path (which produced an unreliable mask here).
    AscendC::Adds(keep, tgtF, -static_cast<float>(this->ignoreIndex_), static_cast<int32_t>(len));
    AscendC::Abs(keep, keep, static_cast<int32_t>(len));
    AscendC::Mins(keep, keep, 1.0f, static_cast<int32_t>(len));

    // 3) x byte offsets = (i*C + idx) * sizeof(float); gather x[i, t_i].
    AscendC::Add(scratch, baseIdx, idx, static_cast<int32_t>(len));
    AscendC::Muls(scratch, scratch, NLL_FLOAT_BYTES, static_cast<int32_t>(len));
    AscendC::Cast(off, scratch, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(len));
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Gather(xGath, xRowsF, off.ReinterpretCast<uint32_t>(), 0U, len);
    AscendC::PipeBarrier<PIPE_ALL>();

    // 4) weight[t_i] (or 1.0 when weight absent). Byte offset = idx * sizeof(float) into wRowF.
    if (this->isWeightPresent_ != 0) {
        AscendC::Muls(scratch, idx, NLL_FLOAT_BYTES, static_cast<int32_t>(len));
        AscendC::Cast(off, scratch, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(len));
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Gather(wGath, wRowF, off.ReinterpretCast<uint32_t>(), 0U, len);
    } else {
        AscendC::Duplicate(wGath, 1.0f, static_cast<int32_t>(len));
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    // 5) loss = -(w * x) * keep  (keep=0 zeroes ignored samples).
    AscendC::Mul(loss, wGath, xGath, static_cast<int32_t>(len));
    AscendC::Muls(loss, loss, -1.0f, static_cast<int32_t>(len));
    AscendC::Mul(loss, loss, keep, static_cast<int32_t>(len));
    AscendC::PipeBarrier<PIPE_ALL>();

    if (this->reduction_ == NLL_REDUCTION_NONE) {
        // per-sample loss straight to y[n0 : n0+len].
        AscendC::DataCopyExtParams yp{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        if constexpr (std::is_same_v<T, float>) {
            AscendC::DataCopyPad(yGm[n0], loss, yp);
        } else {
            LocalTensor<T> yCast = yCastBuf.Get<T>();
            AscendC::Cast(yCast, loss, AscendC::RoundMode::CAST_RINT, static_cast<int32_t>(len));
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(yGm[n0], yCast, yp);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        return;
    }

    // reduction == sum / mean: accumulate loss and effective weight (w * keep).
    LocalTensor<float> wEff = wEffBuf.Get<float>();
    LocalTensor<float> reduceTmp = reduceTmpBuf.Get<float>();
    LocalTensor<float> redDst = redDstBuf.Get<float>();
    AscendC::Mul(wEff, wGath, keep, static_cast<int32_t>(len));
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::ReduceSum<float>(redDst, loss, reduceTmp, static_cast<int32_t>(len));
    AscendC::PipeBarrier<PIPE_ALL>();
    lossSum += redDst.GetValue(0);
    AscendC::ReduceSum<float>(redDst, wEff, reduceTmp, static_cast<int32_t>(len));
    AscendC::PipeBarrier<PIPE_ALL>();
    twSum += redDst.GetValue(0);
}

// ----------------------------------------------------------------------------------------------
// Scalar fallback path (pathological C: cannot stage a tile of x rows in UB)
// ----------------------------------------------------------------------------------------------
template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::ComputeSample(uint64_t n, float& loss, float& w)
{
    int64_t t = static_cast<int64_t>(targetGm.GetValue(n));
    if (t == this->ignoreIndex_) {
        loss = 0.0f;
        w = 0.0f;
        return;
    }
    uint64_t xIdx = n * this->classNum_ + static_cast<uint64_t>(t);
    float wv = 1.0f;
    float xv = 0.0f;
    if constexpr (std::is_same_v<T, float>) {
        if (this->isWeightPresent_ != 0) {
            wv = weightGm.GetValue(static_cast<uint64_t>(t));
        }
        xv = xGm.GetValue(xIdx);
    } else {
        if (this->isWeightPresent_ != 0) {
            wv = Bf16BitsToFloat(weightBitsGm.GetValue(static_cast<uint64_t>(t)));
        }
        xv = Bf16BitsToFloat(xBitsGm.GetValue(xIdx));
    }
    w = wv;
    loss = -wv * xv;
}

template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::ProcessNone(float& lossSum, float& twSum)
{
    uint64_t remaining = this->coreSampleNum_;
    uint64_t off = 0;
    while (remaining > 0) {
        uint32_t curLen = (remaining < this->tileSampleNum_) ? static_cast<uint32_t>(remaining) : this->tileSampleNum_;
        LocalTensor<float> yF = yFloatBuf.Get<float>();
        for (uint32_t i = 0; i < curLen; ++i) {
            float loss = 0.0f;
            float w = 0.0f;
            ComputeSample(this->nStart_ + off + i, loss, w);
            yF.SetValue(i, loss);
            lossSum += loss;
            twSum += w;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(curLen * sizeof(T)), 0, 0, 0};
        if constexpr (std::is_same_v<T, float>) {
            AscendC::DataCopyPad(yGm[this->nStart_ + off], yF, copyParams);
        } else {
            LocalTensor<T> yT = yCastBuf.Get<T>();
            AscendC::Cast(yT, yF, AscendC::RoundMode::CAST_ROUND, curLen);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(yGm[this->nStart_ + off], yT, copyParams);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        off += curLen;
        remaining -= curLen;
    }
}

template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::ProcessReduce(float& lossSum, float& twSum)
{
    for (uint64_t i = 0; i < this->coreSampleNum_; ++i) {
        float loss = 0.0f;
        float w = 0.0f;
        ComputeSample(this->nStart_ + i, loss, w);
        lossSum += loss;
        twSum += w;
    }
}

// ----------------------------------------------------------------------------------------------
// Shared finalize
// ----------------------------------------------------------------------------------------------
template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::WriteScalarToGm(const GlobalTensor<T>& gm, float val)
{
    LocalTensor<float> b = scalarBuf.Get<float>();
    AscendC::Duplicate(b, 0.0f, NLL_SLOT_STRIDE);
    b.SetValue(0, val);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    if constexpr (std::is_same_v<T, float>) {
        AscendC::DataCopyPad(gm, b, copyParams);
    } else {
        LocalTensor<T> bt = scalarCastBuf.Get<T>();
        AscendC::Cast(bt, b, AscendC::RoundMode::CAST_ROUND, NLL_SLOT_STRIDE);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyPad(gm, bt, copyParams);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::WriteScalarOutputs(float gLoss, float gTw)
{
    // torch's nll_loss_forward returns total_weight == 0 for reduction=none (it is not consumed
    // in that mode); for sum/mean it is the sum of the participating weights.
    float twToWrite = gTw;
    if (this->reduction_ != NLL_REDUCTION_NONE) {
        float yval = 0.0f;
        if (this->reduction_ == NLL_REDUCTION_MEAN) {
            yval = (gTw == 0.0f) ? 0.0f : (gLoss / gTw);
        } else { // SUM
            yval = gLoss;
        }
        WriteScalarToGm(yGm, yval);
    } else {
        twToWrite = 0.0f;
    }
    WriteScalarToGm(twGm, twToWrite);
}

template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::Finalize(float lossSum, float twSum)
{
    if constexpr (schMode == NLL_LOSS_TPL_SCH_MODE_0) {
        WriteScalarOutputs(lossSum, twSum);
    } else {
        LocalTensor<float> tmp = scalarBuf.Get<float>();
        AscendC::Duplicate(tmp, 0.0f, NLL_SLOT_STRIDE);
        tmp.SetValue(0, lossSum);
        tmp.SetValue(1, twSum);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SetAtomicAdd<float>();
        AscendC::DataCopy(workGm, tmp, NLL_SLOT_STRIDE);
        AscendC::SetAtomicNone();
        AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                          AscendC::DcciDst::CACHELINE_OUT>(workGm[0]);
        AscendC::SyncAll<true>();
        if (this->blockIdx_ == 0) {
            float gLoss = workGm.GetValue(0);
            float gTw = workGm.GetValue(1);
            WriteScalarOutputs(gLoss, gTw);
        }
    }
}

template <typename T, typename TIdx, uint32_t schMode>
__aicore__ inline void NLLLoss<T, TIdx, schMode>::Process()
{
    float lossSum = 0.0f;
    float twSum = 0.0f;
    if (this->useVectorPath_ != 0) {
        ProcessVector(lossSum, twSum);
    } else if (this->reduction_ == NLL_REDUCTION_NONE) {
        ProcessNone(lossSum, twSum);
    } else {
        ProcessReduce(lossSum, twSum);
    }
    Finalize(lossSum, twSum);
}

} // namespace NsNLLLoss
#endif // NLL_LOSS_H
