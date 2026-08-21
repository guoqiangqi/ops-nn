/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file apply_ftrl_regbase.h
 * \brief ApplyFtrl (FTRL-proximal, V1) hand-written RegBase kernel (arch35 / Ascend950).
 *
 * This is the RegBase rewrite of the former atvoss/DAG implementation
 * (apply_ftrl_dag.h). Functionality / interface / dtype / precision semantics
 * are unchanged; only the kernel implementation paradigm is rewritten to a
 * single-pass hand-written elementwise kernel using the high-order LocalTensor
 * vector API plus an independent high-order Power stage.
 *
 * Per-element FTRL-proximal V1 update (compute order strictly aligned with the
 * original apply_ftrl_dag.h, NO reordering):
 *
 *   accum_new       = accum + grad * grad
 *   index           = -lr_power
 *   accum_new_power = Power(accum_new, index)          // raw accum_new, no abs
 *   accum_power     = Power(accum,     index)          // raw accum,     no abs
 *   linear_new      = linear + grad - (accum_new_power - accum_power) * var / lr
 *   quadratic       = accum_new_power / lr + 2 * l2
 *   sign(linear_new)= [linear_new > 0] - [linear_new < 0]           // 0 at 0
 *   var_new         = (|linear_new| > l1)
 *                        ? (sign(linear_new) * l1 - linear_new) / quadratic
 *                        : 0
 *
 * Outputs (in-place): var_out (declared output), accum, linear (input Ref
 * ports, written back in place). accum stores accum_new, linear stores
 * linear_new.
 *
 * dtype routes (single datatype TilingKey D_T_VAR):
 *   - float      : direct fp32 compute, no Cast.
 *   - half       : Cast in -> fp32 (CAST_NONE), compute in fp32, Cast back
 *                  (CAST_RINT).
 *   - bfloat16_t : Cast in -> fp32 (CAST_NONE), compute in fp32, Cast back
 *                  (CAST_ROUND). Scalar loading uses a 32B LocalTensor +
 *                  vector Cast to dodge the bisheng scalar-path bf16 cast.
 *
 * The Power stage is an independent VF operating on whole-UB LocalTensor<float>
 * blocks (hard-constraint 2): Power only consumes LocalTensor, and its
 * source / destination addresses never overlap (dedicated anpBuf_ / apBuf_).
 *
 * NOTE: op_kernel/CMakeLists.txt builds this with AUTO_SYNC=false, so explicit
 * PipeBarrier<PIPE_V> is inserted between dependent vector ops (queue
 * enqueue/dequeue still provides MTE<->V synchronisation automatically).
 */

#ifndef APPLY_FTRL_REGBASE_H
#define APPLY_FTRL_REGBASE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "apply_ftrl_tiling_data.h"
#include "apply_ftrl_tiling_key.h"

namespace NsApplyFtrl {

using AscendC::Abs;
using AscendC::Add;
using AscendC::Adds;
using AscendC::Cast;
using AscendC::CMPMODE;
using AscendC::CompareScalar;
using AscendC::DataCopyExtParams;
using AscendC::DataCopyPad;
using AscendC::DataCopyPadExtParams;
using AscendC::Div;
using AscendC::Divs;
using AscendC::Duplicate;
using AscendC::GetBlockIdx;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LocalTensor;
using AscendC::Mul;
using AscendC::Muls;
using AscendC::PipeBarrier;
using AscendC::Power;
using AscendC::QuePosition;
using AscendC::RoundMode;
using AscendC::Select;
using AscendC::SELMODE;
using AscendC::SetFlag;
using AscendC::Sub;
using AscendC::TBuf;
using AscendC::TPipe;
using AscendC::TQue;
using AscendC::WaitFlag;

template <typename T>
class ApplyFtrl {
public:
    __aicore__ inline ApplyFtrl() {}

    __aicore__ inline void Init(GM_ADDR var, GM_ADDR accum, GM_ADDR linear, GM_ADDR grad, GM_ADDR lr, GM_ADDR l1,
                                GM_ADDR l2, GM_ADDR lr_power, GM_ADDR varOut, GM_ADDR accumOut, GM_ADDR linearOut,
                                const ApplyFtrlTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitUbBuffers();
    __aicore__ inline void BuildBf16OneConstant();
    __aicore__ inline float LoadScalar(const GlobalTensor<T>& src);

    __aicore__ inline void CopyInTile(int64_t gmOffset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOutTile(int64_t gmOffset, int64_t currentNum);

    // Per-tile fp32 compute kernel, shared by the fp32 native path and the
    // fp16/bf16 cast path. All operands are LocalTensor<float>. varOut/accumOut/
    // linearOut MAY alias var/accum/linear (they do on the fp16/bf16 path); the
    // op ordering below is aliasing-safe for that case.
    __aicore__ inline void ComputeFp32Core(const LocalTensor<float>& var, const LocalTensor<float>& accum,
                                           const LocalTensor<float>& linear, const LocalTensor<float>& grad,
                                           const LocalTensor<float>& varOut, const LocalTensor<float>& accumOut,
                                           const LocalTensor<float>& linearOut, int32_t n);

private:
    TPipe pipe_;
    // IN queues: var / accum / linear / grad, double-buffered.
    TQue<QuePosition::VECIN, 2> varInQue_;
    TQue<QuePosition::VECIN, 2> accumInQue_;
    TQue<QuePosition::VECIN, 2> linearInQue_;
    TQue<QuePosition::VECIN, 2> gradInQue_;
    // OUT queues: var / accum / linear (all three written back in place).
    TQue<QuePosition::VECOUT, 2> varOutQue_;
    TQue<QuePosition::VECOUT, 2> accumOutQue_;
    TQue<QuePosition::VECOUT, 2> linearOutQue_;

    // fp32 cast-buffers (only allocated on the fp16/bf16 path).
    TBuf<QuePosition::VECCALC> varF32Buf_;
    TBuf<QuePosition::VECCALC> accumF32Buf_;
    TBuf<QuePosition::VECCALC> linearF32Buf_;
    TBuf<QuePosition::VECCALC> gradF32Buf_;

    // fp32 scratch compute buffers (both paths share).
    TBuf<QuePosition::VECCALC> anpBuf_;  // accum_new_power (also independent Power dst)
    TBuf<QuePosition::VECCALC> apBuf_;   // accum_power     (also reused for the sign "ones")
    TBuf<QuePosition::VECCALC> t0Buf_;   // rolling temp 0
    TBuf<QuePosition::VECCALC> t1Buf_;   // rolling temp 1
    TBuf<QuePosition::VECCALC> maskBuf_; // uint8 compare mask (fp32-sized allocation)

    // bf16 scalar-load scratch (32B each) + bf16(1.0) const buffer.
    TBuf<QuePosition::VECCALC> scalarLoadBuf_;
    TBuf<QuePosition::VECCALC> scalarLoadF32Buf_;
    TBuf<QuePosition::VECCALC> bf16ConstBuf_;

    GlobalTensor<T> varGm_;
    GlobalTensor<T> accumGm_;
    GlobalTensor<T> linearGm_;
    GlobalTensor<T> gradGm_;
    GlobalTensor<T> lrGm_;
    GlobalTensor<T> l1Gm_;
    GlobalTensor<T> l2Gm_;
    GlobalTensor<T> lrPowerGm_;
    GlobalTensor<T> varOutGm_;
    GlobalTensor<T> accumOutGm_;
    GlobalTensor<T> linearOutGm_;

    // Scalars loaded from GM at Init, promoted to float regardless of dtype.
    float lrScalar_ = 0.0f;
    float l1Scalar_ = 0.0f;
    float l2Scalar_ = 0.0f;
    float lrPowerScalar_ = 0.0f;

    int64_t blockOffset_ = 0;
    int64_t blockLen_ = 0;
    int64_t ubFactor_ = 0;
};

// =============================================================================
// LoadScalar: read element [0] of a 1-element GM tensor into a float register.
//   fp32 / fp16 : direct GetValue + static_cast<float>.
//   bfloat16_t  : DMA into a 32B bf16 LocalTensor, vector Cast bf16->fp32, then
//                 read [0]. Avoids the unsupported scalar-path bf16 cast.
// =============================================================================
template <typename T>
__aicore__ inline float ApplyFtrl<T>::LoadScalar(const GlobalTensor<T>& src)
{
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        LocalTensor<T> tmp = scalarLoadBuf_.template Get<T>();
        LocalTensor<float> tmpF32 = scalarLoadF32Buf_.template Get<float>();

        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(sizeof(T));
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(tmp, src, params, pad);

        event_t evtMte2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(evtMte2V);
        WaitFlag<HardEvent::MTE2_V>(evtMte2V);

        constexpr int32_t kBlockF32 = 32 / sizeof(float);
        Cast(tmpF32, tmp, RoundMode::CAST_NONE, kBlockF32);

        event_t evtVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(evtVS);
        WaitFlag<HardEvent::V_S>(evtVS);

        return tmpF32.GetValue(0);
    } else {
        return static_cast<float>(src.GetValue(0));
    }
}

// =============================================================================
// InitUbBuffers: allocate UB for the chosen dtype path.
// =============================================================================
template <typename T>
__aicore__ inline void ApplyFtrl<T>::InitUbBuffers()
{
    pipe_.InitBuffer(varInQue_, 2, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(accumInQue_, 2, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(linearInQue_, 2, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(gradInQue_, 2, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(varOutQue_, 2, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(accumOutQue_, 2, ubFactor_ * sizeof(T));
    pipe_.InitBuffer(linearOutQue_, 2, ubFactor_ * sizeof(T));

    if constexpr (!std::is_same_v<T, float>) {
        pipe_.InitBuffer(varF32Buf_, ubFactor_ * sizeof(float));
        pipe_.InitBuffer(accumF32Buf_, ubFactor_ * sizeof(float));
        pipe_.InitBuffer(linearF32Buf_, ubFactor_ * sizeof(float));
        pipe_.InitBuffer(gradF32Buf_, ubFactor_ * sizeof(float));
    }

    if constexpr (std::is_same_v<T, bfloat16_t>) {
        pipe_.InitBuffer(scalarLoadBuf_, 32);
        pipe_.InitBuffer(scalarLoadF32Buf_, 32);
        pipe_.InitBuffer(bf16ConstBuf_, 32);
    }

    pipe_.InitBuffer(anpBuf_, ubFactor_ * sizeof(float));
    pipe_.InitBuffer(apBuf_, ubFactor_ * sizeof(float));
    pipe_.InitBuffer(t0Buf_, ubFactor_ * sizeof(float));
    pipe_.InitBuffer(t1Buf_, ubFactor_ * sizeof(float));
    pipe_.InitBuffer(maskBuf_, ubFactor_ * sizeof(float));
}

// =============================================================================
// BuildBf16OneConstant: build a bf16(1.0) via the supported vector Cast path.
//   CopyInTile reads slot [0] to pre-fill the accum tail. No-op for non-bf16.
// =============================================================================
template <typename T>
__aicore__ inline void ApplyFtrl<T>::BuildBf16OneConstant()
{
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        LocalTensor<float> oneF32 = scalarLoadF32Buf_.template Get<float>();
        LocalTensor<T> oneConst = bf16ConstBuf_.template Get<T>();
        constexpr int32_t kBlockF32 = 32 / sizeof(float);
        Duplicate(oneF32, 1.0f, kBlockF32);
        PipeBarrier<PIPE_V>();
        Cast(oneConst, oneF32, RoundMode::CAST_ROUND, kBlockF32);
        event_t evtVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(evtVS);
        WaitFlag<HardEvent::V_S>(evtVS);
    }
}

// =============================================================================
// Init
// =============================================================================
template <typename T>
__aicore__ inline void ApplyFtrl<T>::Init(GM_ADDR var, GM_ADDR accum, GM_ADDR linear, GM_ADDR grad, GM_ADDR lr,
                                          GM_ADDR l1, GM_ADDR l2, GM_ADDR lr_power, GM_ADDR varOut, GM_ADDR accumOut,
                                          GM_ADDR linearOut, const ApplyFtrlTilingData* tilingData)
{
    ubFactor_ = tilingData->ubFactor;

    // Empty tensor / degenerate tiling: record zero length, Process() short-circuits.
    if (tilingData->totalElements == 0 || tilingData->blockFactor == 0) {
        blockOffset_ = 0;
        blockLen_ = 0;
        return;
    }

    blockOffset_ = tilingData->blockFactor * static_cast<int64_t>(GetBlockIdx());
    int64_t remaining = tilingData->totalElements - blockOffset_;
    if (remaining <= 0) {
        blockLen_ = 0;
        return;
    }
    blockLen_ = (remaining > tilingData->blockFactor) ? tilingData->blockFactor : remaining;

    varGm_.SetGlobalBuffer((__gm__ T*)var + blockOffset_, blockLen_);
    accumGm_.SetGlobalBuffer((__gm__ T*)accum + blockOffset_, blockLen_);
    linearGm_.SetGlobalBuffer((__gm__ T*)linear + blockOffset_, blockLen_);
    gradGm_.SetGlobalBuffer((__gm__ T*)grad + blockOffset_, blockLen_);
    varOutGm_.SetGlobalBuffer((__gm__ T*)varOut + blockOffset_, blockLen_);
    accumOutGm_.SetGlobalBuffer((__gm__ T*)accumOut + blockOffset_, blockLen_);
    linearOutGm_.SetGlobalBuffer((__gm__ T*)linearOut + blockOffset_, blockLen_);

    lrGm_.SetGlobalBuffer((__gm__ T*)lr, 1);
    l1Gm_.SetGlobalBuffer((__gm__ T*)l1, 1);
    l2Gm_.SetGlobalBuffer((__gm__ T*)l2, 1);
    lrPowerGm_.SetGlobalBuffer((__gm__ T*)lr_power, 1);

    InitUbBuffers();

    lrScalar_ = LoadScalar(lrGm_);
    l1Scalar_ = LoadScalar(l1Gm_);
    l2Scalar_ = LoadScalar(l2Gm_);
    lrPowerScalar_ = LoadScalar(lrPowerGm_);

    BuildBf16OneConstant();
}

// =============================================================================
// CopyInTile: pad-aware DataCopyPad of var / accum / linear / grad.
//   Tail padding: var/linear/grad pad 0; accum pad 1 so accum_new = 1 and
//   Power(accum_new, index) / Power(accum, index) stay finite on pad lanes
//   (elementwise: pad lanes never affect real lanes and are never written back,
//   but keeping them finite avoids Inf/NaN in intermediate registers).
// =============================================================================
template <typename T>
__aicore__ inline void ApplyFtrl<T>::CopyInTile(int64_t gmOffset, int64_t currentNum)
{
    LocalTensor<T> varLocal = varInQue_.template AllocTensor<T>();
    LocalTensor<T> accumLocal = accumInQue_.template AllocTensor<T>();
    LocalTensor<T> linearLocal = linearInQue_.template AllocTensor<T>();
    LocalTensor<T> gradLocal = gradInQue_.template AllocTensor<T>();

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    constexpr int64_t kAlignBlock = 32 / sizeof(T);
    int64_t alignedNum = ((currentNum + kAlignBlock - 1) / kAlignBlock) * kAlignBlock;
    uint8_t rightPadCount = static_cast<uint8_t>(alignedNum - currentNum);

    if constexpr (std::is_same_v<T, bfloat16_t>) {
        // bf16: scalar-construction-free padding. var/linear/grad pad with the
        // int-zero bit pattern; accum pre-filled with cached bf16(1.0).
        DataCopyPadExtParams<T> padIntZeroParams{true, 0, rightPadCount, 0};
        DataCopyPadExtParams<T> padNoneParams{false, 0, 0, 0};

        LocalTensor<T> oneConst = bf16ConstBuf_.template Get<T>();
        T oneVal = oneConst.GetValue(0);
        event_t evtSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(evtSV);
        WaitFlag<HardEvent::S_V>(evtSV);
        Duplicate(accumLocal, oneVal, static_cast<int32_t>(alignedNum));
        event_t evtVMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(evtVMte2);
        WaitFlag<HardEvent::V_MTE2>(evtVMte2);

        DataCopyPad(varLocal, varGm_[gmOffset], copyParams, padIntZeroParams);
        DataCopyPad(accumLocal, accumGm_[gmOffset], copyParams, padNoneParams);
        DataCopyPad(linearLocal, linearGm_[gmOffset], copyParams, padIntZeroParams);
        DataCopyPad(gradLocal, gradGm_[gmOffset], copyParams, padIntZeroParams);
    } else {
        DataCopyPadExtParams<T> padZeroParams{true, 0, rightPadCount, static_cast<T>(0)};
        DataCopyPadExtParams<T> padOneParams{true, 0, rightPadCount, static_cast<T>(1.0f)};

        DataCopyPad(varLocal, varGm_[gmOffset], copyParams, padZeroParams);
        DataCopyPad(accumLocal, accumGm_[gmOffset], copyParams, padOneParams);
        DataCopyPad(linearLocal, linearGm_[gmOffset], copyParams, padZeroParams);
        DataCopyPad(gradLocal, gradGm_[gmOffset], copyParams, padZeroParams);
    }

    varInQue_.EnQue(varLocal);
    accumInQue_.EnQue(accumLocal);
    linearInQue_.EnQue(linearLocal);
    gradInQue_.EnQue(gradLocal);
}

// =============================================================================
// ComputeFp32Core: FTRL-proximal V1 in fp32. Op order strictly follows
//   apply_ftrl_dag.h. varOut/accumOut/linearOut may alias var/accum/linear.
// =============================================================================
template <typename T>
__aicore__ inline void ApplyFtrl<T>::ComputeFp32Core(const LocalTensor<float>& var, const LocalTensor<float>& accum,
                                                     const LocalTensor<float>& linear, const LocalTensor<float>& grad,
                                                     const LocalTensor<float>& varOut,
                                                     const LocalTensor<float>& accumOut,
                                                     const LocalTensor<float>& linearOut, int32_t n)
{
    LocalTensor<float> anp = anpBuf_.template Get<float>();
    LocalTensor<float> ap = apBuf_.template Get<float>();
    LocalTensor<float> t0 = t0Buf_.template Get<float>();
    LocalTensor<float> t1 = t1Buf_.template Get<float>();
    LocalTensor<uint8_t> mask = maskBuf_.template Get<uint8_t>();

    const float index = -lrPowerScalar_; // DAG OpIndex = Muls(lr_power, -1)
    const float lr = lrScalar_;
    const float l1 = l1Scalar_;
    const float twoL2 = 2.0f * l2Scalar_; // DAG OpL2Mul2 = Muls(l2, 2)

    // accum_new = accum + grad*grad
    Mul(t0, grad, grad, n); // t0 = grad^2
    PipeBarrier<PIPE_V>();
    Add(t1, accum, t0, n); // t1 = accum_new
    PipeBarrier<PIPE_V>();

    // Independent Power stage (hard-constraint 2): whole-UB LocalTensor<float>,
    // src/dst non-overlapping (t1 -> anp, accum -> ap).
    Power<float>(anp, t1, index, n); // anp = accum_new_power
    PipeBarrier<PIPE_V>();
    Power<float>(ap, accum, index, n); // ap  = accum_power  (raw accum, no abs)
    PipeBarrier<PIPE_V>();

    // accum output = accum_new (accum was last read by the Power above).
    Adds(accumOut, t1, 0.0f, n);
    PipeBarrier<PIPE_V>();

    // linear_new = linear + grad - (accum_new_power - accum_power) * var / lr
    Sub(t0, anp, ap, n); // t0 = anp - ap
    PipeBarrier<PIPE_V>();
    Mul(t0, t0, var, n); // t0 = (anp - ap) * var
    PipeBarrier<PIPE_V>();
    Divs(t0, t0, lr, n); // t0 = (anp - ap) * var / lr
    PipeBarrier<PIPE_V>();
    Sub(t0, grad, t0, n); // t0 = grad - t0
    PipeBarrier<PIPE_V>();
    Add(linearOut, linear, t0, n); // linearOut = linear + t0 = linear_new
    PipeBarrier<PIPE_V>();

    // sign(linear_new) = [linear_new > 0] - [linear_new < 0]
    Duplicate(ap, 1.0f, n); // ones (ap free after accum_power consumed)
    PipeBarrier<PIPE_V>();
    CompareScalar(mask, linearOut, 0.0f, CMPMODE::GT, n);
    PipeBarrier<PIPE_V>();
    Select(t0, mask, ap, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n); // t0 = [ln > 0]
    PipeBarrier<PIPE_V>();
    CompareScalar(mask, linearOut, 0.0f, CMPMODE::LT, n);
    PipeBarrier<PIPE_V>();
    Select(t1, mask, ap, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n); // t1 = [ln < 0]
    PipeBarrier<PIPE_V>();
    Sub(t0, t0, t1, n); // t0 = sign
    PipeBarrier<PIPE_V>();

    // numerator = sign * l1 - linear_new
    Muls(t0, t0, l1, n); // t0 = sign * l1
    PipeBarrier<PIPE_V>();
    Sub(t0, t0, linearOut, n); // t0 = sign*l1 - linear_new
    PipeBarrier<PIPE_V>();

    // quadratic = accum_new_power / lr + 2 * l2
    Divs(t1, anp, lr, n); // t1 = anp / lr
    PipeBarrier<PIPE_V>();
    Adds(t1, t1, twoL2, n); // t1 = quadratic
    PipeBarrier<PIPE_V>();

    // var_select_true = numerator / quadratic
    Div(t0, t0, t1, n);
    PipeBarrier<PIPE_V>();

    // var_new = (|linear_new| > l1) ? var_select_true : 0
    Abs(t1, linearOut, n); // t1 = |linear_new|
    PipeBarrier<PIPE_V>();
    CompareScalar(mask, t1, l1, CMPMODE::GT, n);
    PipeBarrier<PIPE_V>();
    Select(varOut, mask, t0, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
    PipeBarrier<PIPE_V>();
}

// =============================================================================
// Compute: DeQue -> [Cast in] -> ComputeFp32Core -> [Cast out] -> EnQue.
// =============================================================================
template <typename T>
__aicore__ inline void ApplyFtrl<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> varLocal = varInQue_.template DeQue<T>();
    LocalTensor<T> accumLocal = accumInQue_.template DeQue<T>();
    LocalTensor<T> linearLocal = linearInQue_.template DeQue<T>();
    LocalTensor<T> gradLocal = gradInQue_.template DeQue<T>();

    LocalTensor<T> varOutLocal = varOutQue_.template AllocTensor<T>();
    LocalTensor<T> accumOutLocal = accumOutQue_.template AllocTensor<T>();
    LocalTensor<T> linearOutLocal = linearOutQue_.template AllocTensor<T>();

    constexpr int64_t kAlignBlockF32 = 32 / sizeof(float);
    int64_t alignedNum = ((currentNum + kAlignBlockF32 - 1) / kAlignBlockF32) * kAlignBlockF32;
    int32_t n = static_cast<int32_t>(alignedNum);

    if constexpr (std::is_same_v<T, float>) {
        ComputeFp32Core(varLocal, accumLocal, linearLocal, gradLocal, varOutLocal, accumOutLocal, linearOutLocal, n);
    } else {
        LocalTensor<float> varF32 = varF32Buf_.template Get<float>();
        LocalTensor<float> accumF32 = accumF32Buf_.template Get<float>();
        LocalTensor<float> linearF32 = linearF32Buf_.template Get<float>();
        LocalTensor<float> gradF32 = gradF32Buf_.template Get<float>();

        Cast(varF32, varLocal, RoundMode::CAST_NONE, n);
        Cast(accumF32, accumLocal, RoundMode::CAST_NONE, n);
        Cast(linearF32, linearLocal, RoundMode::CAST_NONE, n);
        Cast(gradF32, gradLocal, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();

        // Outputs alias the fp32 input cast-buffers; ComputeFp32Core ordering is
        // aliasing-safe (see per-step comments).
        ComputeFp32Core(varF32, accumF32, linearF32, gradF32, varF32, accumF32, linearF32, n);
        PipeBarrier<PIPE_V>();

        if constexpr (std::is_same_v<T, bfloat16_t>) {
            Cast(varOutLocal, varF32, RoundMode::CAST_ROUND, n);
            Cast(accumOutLocal, accumF32, RoundMode::CAST_ROUND, n);
            Cast(linearOutLocal, linearF32, RoundMode::CAST_ROUND, n);
        } else {
            Cast(varOutLocal, varF32, RoundMode::CAST_RINT, n);
            Cast(accumOutLocal, accumF32, RoundMode::CAST_RINT, n);
            Cast(linearOutLocal, linearF32, RoundMode::CAST_RINT, n);
        }
        PipeBarrier<PIPE_V>();
    }

    varOutQue_.template EnQue<T>(varOutLocal);
    accumOutQue_.template EnQue<T>(accumOutLocal);
    linearOutQue_.template EnQue<T>(linearOutLocal);

    varInQue_.FreeTensor(varLocal);
    accumInQue_.FreeTensor(accumLocal);
    linearInQue_.FreeTensor(linearLocal);
    gradInQue_.FreeTensor(gradLocal);
}

// =============================================================================
// CopyOutTile: write var / accum / linear back to their in-place GM slots.
// =============================================================================
template <typename T>
__aicore__ inline void ApplyFtrl<T>::CopyOutTile(int64_t gmOffset, int64_t currentNum)
{
    LocalTensor<T> varOutLocal = varOutQue_.template DeQue<T>();
    LocalTensor<T> accumOutLocal = accumOutQue_.template DeQue<T>();
    LocalTensor<T> linearOutLocal = linearOutQue_.template DeQue<T>();

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currentNum * sizeof(T));
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    DataCopyPad(varOutGm_[gmOffset], varOutLocal, copyParams);
    DataCopyPad(accumOutGm_[gmOffset], accumOutLocal, copyParams);
    DataCopyPad(linearOutGm_[gmOffset], linearOutLocal, copyParams);

    varOutQue_.FreeTensor(varOutLocal);
    accumOutQue_.FreeTensor(accumOutLocal);
    linearOutQue_.FreeTensor(linearOutLocal);
}

// =============================================================================
// Process: loop over UB-sized chunks.
// =============================================================================
template <typename T>
__aicore__ inline void ApplyFtrl<T>::Process()
{
    if (blockLen_ <= 0) {
        return;
    }
    int64_t loopCount = (blockLen_ + ubFactor_ - 1) / ubFactor_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t gmOffset = i * ubFactor_;
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLen_ - gmOffset) : ubFactor_;
        CopyInTile(gmOffset, currentNum);
        Compute(currentNum);
        CopyOutTile(gmOffset, currentNum);
    }
}

} // namespace NsApplyFtrl

#endif // APPLY_FTRL_REGBASE_H
