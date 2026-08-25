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
 * register-level RegBase kernel: the pre-Power and post-Power arithmetic are
 * each fused into a single register VF (__simd_vf__ + AscendC::Reg::* with
 * RegTensor / MaskReg / LoadAlign / StoreAlign), and the Power stage is an
 * independent high-order VF between them.
 *
 * Three-stage data flow (VF operands are __ubuf__ float*, Power consumes UB
 * LocalTensor, so the stages hand off through UB):
 *   VF1 (register, pre-Power) : accum_new = accum + grad*grad, and stage the two
 *                               Power operands contiguously: powSrc = [accum_new | accum]
 *   Power (high-order, indep) : ONE fused Power over powSrc -> powDst = [anp | ap]
 *                               (anp = Power(accum_new,index), ap = Power(accum,index)).
 *                               Elementwise => bit-identical to two separate Power
 *                               calls, but pays the double-float setup/fill once and
 *                               drops the inter-Power barrier (higher vector-busy ratio).
 *   VF2 (register, post-Power): linear_new / quadratic / sign / var_new,
 *                               and accum_out = accum_new.
 * The per-tile element count `count` is the real currentNum; the register VFs
 * handle the tail via MaskReg (UpdateMask), so pad lanes never affect results.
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
 * source / destination addresses never overlap (dedicated powSrcBuf_ / powDstBuf_,
 * each 2*ubFactor floats holding the [accum_new|accum] and [anp|ap] halves).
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

using AscendC::Cast;
using AscendC::DataCopyExtParams;
using AscendC::DataCopyPad;
using AscendC::DataCopyPadExtParams;
using AscendC::Duplicate;
using AscendC::GetBlockIdx;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::LocalTensor;
using AscendC::PipeBarrier;
using AscendC::Power;
using AscendC::QuePosition;
using AscendC::RoundMode;
using AscendC::SetFlag;
using AscendC::TBuf;
using AscendC::TPipe;
using AscendC::TQue;
using AscendC::WaitFlag;

// =============================================================================
// Register-level VF bodies (arch35 / DAV_3510). Namespace-scope __simd_vf__
// free functions invoked via asc_vf_call from ComputeFp32Core. They always run
// in fp32 (the fp16/bf16 paths Cast to fp32 first). count == real element count;
// the tail of the last VL-chunk is masked off by UpdateMask.
// =============================================================================

// VF1 (pre-Power, register-fused): accum_new = accum + grad * grad, AND stage the
// two Power operands contiguously in one buffer so the two Power calls fuse into
// one. accReg (raw accum) is already loaded to compute accum_new, so writing it a
// second time into the second half (accumCopyOut = powSrc + alignedN) is one extra
// StoreAlign of an already-live register — near free. Layout produced:
//   powSrc[0 .. count)          = accum_new   (Power src half A -> anp)
//   powSrc[alignedN .. +count)  = accum       (Power src half B -> ap)
// A single Power over [0, alignedN+count) then yields both anp and ap, removing the
// second Power's fixed double-float setup/fill and the inter-Power PipeBarrier.
template <typename T>
__simd_vf__ inline void ApplyFtrlPreVF(__ubuf__ T* accumNewOut, __ubuf__ T* accumCopyOut, __ubuf__ T* accum,
                                       __ubuf__ T* grad, uint32_t count, uint32_t VL, uint16_t rep)
{
    using namespace AscendC::Reg;
    RegTensor<T> accReg, gradReg, tmpReg;
    MaskReg mask;
    AddrReg aReg;

    for (uint16_t i = 0; i < rep; ++i) {
        aReg = CreateAddrReg<T>(i, VL);
        mask = UpdateMask<T>(count);
        LoadAlign(accReg, accum, aReg);
        LoadAlign(gradReg, grad, aReg);
        Mul<T>(tmpReg, gradReg, gradReg, mask);       // grad^2
        Add<T>(tmpReg, accReg, tmpReg, mask);         // accum + grad^2 = accum_new
        StoreAlign(accumNewOut, tmpReg, aReg, mask);  // -> powSrc first half (anp src)
        StoreAlign(accumCopyOut, accReg, aReg, mask); // raw accum -> powSrc second half (ap src)
    }
}

// VF2 (post-Power, register-fused): compute order strictly follows the DAG.
//   linear_new = linear + grad - (anp - ap) * var / lr
//   quadratic  = anp / lr + 2*l2
//   sign       = [linear_new > 0] - [linear_new < 0]
//   var_new    = (|linear_new| > l1) ? (sign*l1 - linear_new) / quadratic : 0
//   accum_out  = accum_new
// The register has no Divs, so "/ lr" uses a broadcast lrReg + tensor Div (true
// division, matching the original Divs semantics). varOut/accumOut/linearOut may
// alias var/accum/linear (fp16/bf16 path): every input is loaded before the
// aliased output is stored, and accum is already consumed by Power beforehand.
template <typename T>
__simd_vf__ inline void ApplyFtrlPostVF(__ubuf__ T* varOut, __ubuf__ T* accumOut, __ubuf__ T* linearOut,
                                        __ubuf__ T* anp, __ubuf__ T* ap, __ubuf__ T* var, __ubuf__ T* linear,
                                        __ubuf__ T* grad, __ubuf__ T* accumNew, T lr, T l1, T twoL2, uint32_t count,
                                        uint32_t VL, uint16_t rep)
{
    using namespace AscendC::Reg;
    RegTensor<T> anpReg, apReg, varReg, linReg, gradReg, accNewReg;
    RegTensor<T> lnReg, quadReg, numReg, signReg, posReg, negReg, tmpReg;
    RegTensor<T> lrReg, oneReg, zeroReg;
    MaskReg mask, mGt, mLt, mAbs;
    AddrReg aReg;

    // Loop-invariant constant registers.
    Duplicate<T, T, RegTensor<T>>(lrReg, lr);
    Duplicate<T, T, RegTensor<T>>(oneReg, T(1.0));
    Duplicate<T, T, RegTensor<T>>(zeroReg, T(0.0));

    for (uint16_t i = 0; i < rep; ++i) {
        aReg = CreateAddrReg<T>(i, VL);
        mask = UpdateMask<T>(count);

        LoadAlign(anpReg, anp, aReg);
        LoadAlign(apReg, ap, aReg);
        LoadAlign(varReg, var, aReg);
        LoadAlign(linReg, linear, aReg);
        LoadAlign(gradReg, grad, aReg);

        // linear_new = linear + grad - (anp - ap) * var / lr
        Sub<T>(tmpReg, anpReg, apReg, mask);   // anp - ap
        Mul<T>(tmpReg, tmpReg, varReg, mask);  // * var
        Div<T>(tmpReg, tmpReg, lrReg, mask);   // / lr
        Sub<T>(tmpReg, gradReg, tmpReg, mask); // grad - tmp
        Add<T>(lnReg, linReg, tmpReg, mask);   // linear_new

        // quadratic = anp / lr + 2*l2
        Div<T>(quadReg, anpReg, lrReg, mask);
        Adds<T>(quadReg, quadReg, twoL2, mask);

        // sign(linear_new) = [linear_new > 0] - [linear_new < 0]
        Compares<T, AscendC::CMPMODE::GT>(mGt, lnReg, T(0.0), mask);
        Select<T>(posReg, oneReg, zeroReg, mGt); // [linear_new > 0]
        Compares<T, AscendC::CMPMODE::LT>(mLt, lnReg, T(0.0), mask);
        Select<T>(negReg, oneReg, zeroReg, mLt); // [linear_new < 0]
        Sub<T>(signReg, posReg, negReg, mask);   // sign

        // numerator = sign*l1 - linear_new ; var_select = numerator / quadratic
        Muls<T>(numReg, signReg, l1, mask);
        Sub<T>(numReg, numReg, lnReg, mask);
        Div<T>(numReg, numReg, quadReg, mask);

        // var_new = (|linear_new| > l1) ? var_select : 0
        Abs<T>(tmpReg, lnReg, mask);
        Compares<T, AscendC::CMPMODE::GT>(mAbs, tmpReg, l1, mask);
        Select<T>(tmpReg, numReg, zeroReg, mAbs); // reuse tmpReg as var_new

        // accum_out = accum_new (accum already consumed by Power).
        LoadAlign(accNewReg, accumNew, aReg);

        StoreAlign(varOut, tmpReg, aReg, mask);
        StoreAlign(linearOut, lnReg, aReg, mask);
        StoreAlign(accumOut, accNewReg, aReg, mask);
    }
}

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
    __aicore__ inline void LoadAllScalars();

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

    // fp32 scratch compute buffers (both paths share). Fused-Power layout: one
    // contiguous src buffer holds [accum_new | accum] and one contiguous dst buffer
    // holds [anp | ap], so the two Power calls collapse into a single Power over the
    // whole span (each 2 * ubFactor floats). Non-overlapping src/dst (hard-constraint 2).
    TBuf<QuePosition::VECCALC> powSrcBuf_; // [accum_new | accum]  (Power src, 2*ubFactor)
    TBuf<QuePosition::VECCALC> powDstBuf_; // [anp | ap]           (Power dst, 2*ubFactor)
    // Explicitly reserved Power sharedTmpBuffer. Its byte size (powTmpBytes_) is
    // computed on the host from the documented Power tiling API
    // (GetPowerTmpBufferFactorSize) and passed via TilingData, so the fused Power's
    // temporary space is sized exactly for a single, non-chunked (peak-performance)
    // pass instead of being implicitly popped from whatever UB happens to be free.
    TBuf<QuePosition::VECCALC> powTmpBuf_;

    // Batched scalar prefetch: lr / l1 / l2 / lr_power staged in 4 aligned 32B
    // slots of one UB buffer so the 4 GM reads issue back-to-back and settle on a
    // single sync (bf16 additionally collapses to one Cast + one V_S sync).
    TBuf<QuePosition::VECCALC> scalarBatchBuf_;    // 4*32B, all dtypes
    TBuf<QuePosition::VECCALC> scalarBatchF32Buf_; // bf16: batched Cast dst + one-const scratch
    TBuf<QuePosition::VECCALC> bf16ConstBuf_;      // cached bf16(1.0)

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
    // Bytes for the fused Power sharedTmpBuffer (host-computed, see TilingData).
    int64_t powTmpBytes_ = 0;
};

// =============================================================================
// LoadAllScalars: batched prefetch of lr / l1 / l2 / lr_power.
//   The 4 one-element GM reads are issued back-to-back into 4 aligned 32B slots
//   of one UB buffer, so their GM latencies overlap and settle on a SINGLE sync
//   (previously each scalar paid its own round-trip; head-overhead cut matters
//   most on tiny shapes, whose kernel time is a fixed floor).
//   fp32 / fp16 : one MTE2->S sync, then read the 4 slots (fp16 static_cast).
//   bfloat16_t  : one MTE2->V sync, ONE vector Cast over the whole 4-slot span,
//                 one V->S sync, then read (collapses 4 Cast + 8 syncs to 1 + 2).
//                 Avoids the unsupported scalar-path bf16 cast.
// =============================================================================
template <typename T>
__aicore__ inline void ApplyFtrl<T>::LoadAllScalars()
{
    // elems per data-block slot (block size from GetDataBlockSizeInBytes, not a literal 32)
    constexpr int32_t SL = static_cast<int32_t>(AscendC::GetDataBlockSizeInBytes()) / static_cast<int32_t>(sizeof(T));
    LocalTensor<T> buf = scalarBatchBuf_.template Get<T>(); // 4*SL elems (4 data blocks)

    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = static_cast<uint32_t>(sizeof(T));
    params.srcStride = 0;
    params.dstStride = 0;
    DataCopyPadExtParams<T> pad{false, 0, 0, 0};

    // 4 back-to-back async single-element copies into 4 aligned slots.
    DataCopyPad(buf[0 * SL], lrGm_, params, pad);
    DataCopyPad(buf[1 * SL], l1Gm_, params, pad);
    DataCopyPad(buf[2 * SL], l2Gm_, params, pad);
    DataCopyPad(buf[3 * SL], lrPowerGm_, params, pad);

    if constexpr (std::is_same_v<T, bfloat16_t>) {
        event_t evtMte2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(evtMte2V);
        WaitFlag<HardEvent::MTE2_V>(evtMte2V);

        LocalTensor<float> f32 = scalarBatchF32Buf_.template Get<float>();
        Cast(f32, buf, RoundMode::CAST_NONE, 4 * SL); // one Cast over the whole span

        event_t evtVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(evtVS);
        WaitFlag<HardEvent::V_S>(evtVS);

        lrScalar_ = f32.GetValue(0 * SL);
        l1Scalar_ = f32.GetValue(1 * SL);
        l2Scalar_ = f32.GetValue(2 * SL);
        lrPowerScalar_ = f32.GetValue(3 * SL);
    } else {
        event_t evtMte2S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(evtMte2S);
        WaitFlag<HardEvent::MTE2_S>(evtMte2S);

        lrScalar_ = static_cast<float>(buf.GetValue(0 * SL));
        l1Scalar_ = static_cast<float>(buf.GetValue(1 * SL));
        l2Scalar_ = static_cast<float>(buf.GetValue(2 * SL));
        lrPowerScalar_ = static_cast<float>(buf.GetValue(3 * SL));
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

    // Batched scalar buffer: 4 aligned data-block slots (block size from
    // GetDataBlockSizeInBytes, not a literal 32), all dtypes.
    constexpr int32_t kBlockBytes = static_cast<int32_t>(AscendC::GetDataBlockSizeInBytes());
    pipe_.InitBuffer(scalarBatchBuf_, 4 * kBlockBytes);
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        // bf16 Cast dst: 4 slots x (block/sizeof(bf16)) bf16 elem, cast to fp32 (also
        // reused as the fp32 scratch for BuildBf16OneConstant).
        constexpr int32_t kBf16PerBlock = kBlockBytes / static_cast<int32_t>(sizeof(T));
        pipe_.InitBuffer(scalarBatchF32Buf_, 4 * kBf16PerBlock * static_cast<int32_t>(sizeof(float)));
        pipe_.InitBuffer(bf16ConstBuf_, kBlockBytes);
    }

    // Fused Power: src/dst each span both halves ([accum_new|accum] / [anp|ap]).
    pipe_.InitBuffer(powSrcBuf_, 2 * ubFactor_ * sizeof(float));
    pipe_.InitBuffer(powDstBuf_, 2 * ubFactor_ * sizeof(float));

    // Explicitly reserve the fused-Power sharedTmpBuffer (host-computed size). The
    // fused Power span is 2*ubFactor floats; powTmpBytes_ was sized on the host from
    // GetPowerTmpBufferFactorSize for exactly that span, so the Power runs in one pass.
    pipe_.InitBuffer(powTmpBuf_, static_cast<int32_t>(powTmpBytes_));
}

// =============================================================================
// BuildBf16OneConstant: build a bf16(1.0) via the supported vector Cast path.
//   CopyInTile reads slot [0] to pre-fill the accum tail. No-op for non-bf16.
// =============================================================================
template <typename T>
__aicore__ inline void ApplyFtrl<T>::BuildBf16OneConstant()
{
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        LocalTensor<float> oneF32 = scalarBatchF32Buf_.template Get<float>();
        LocalTensor<T> oneConst = bf16ConstBuf_.template Get<T>();
        constexpr int32_t kBlockF32 = static_cast<int32_t>(AscendC::GetDataBlockSizeInBytes()) / sizeof(float);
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
    powTmpBytes_ = tilingData->powTmpBytes;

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

    LoadAllScalars();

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

    constexpr int64_t kAlignBlock = static_cast<int64_t>(AscendC::GetDataBlockSizeInBytes()) / sizeof(T);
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
// ComputeFp32Core: FTRL-proximal V1 in fp32, register-level RegBase. Splits into
//   VF1 (pre-Power, __simd_vf__) -> one fused Power (high-order, independent) ->
//   VF2 (post-Power, __simd_vf__). Compute order strictly follows apply_ftrl_dag.h.
//   `n` is the real element count for this tile; the VFs mask their own tails.
//   varOut/accumOut/linearOut may alias var/accum/linear (fp16/bf16 path).
// =============================================================================
template <typename T>
__aicore__ inline void ApplyFtrl<T>::ComputeFp32Core(const LocalTensor<float>& var, const LocalTensor<float>& accum,
                                                     const LocalTensor<float>& linear, const LocalTensor<float>& grad,
                                                     const LocalTensor<float>& varOut,
                                                     const LocalTensor<float>& accumOut,
                                                     const LocalTensor<float>& linearOut, int32_t n)
{
    LocalTensor<float> powSrc = powSrcBuf_.template Get<float>(); // [accum_new | accum]
    LocalTensor<float> powDst = powDstBuf_.template Get<float>(); // [anp | ap]

    const float index = -lrPowerScalar_; // DAG OpIndex = Muls(lr_power, -1)
    const float lr = lrScalar_;
    const float l1 = l1Scalar_;
    const float twoL2 = 2.0f * l2Scalar_; // DAG OpL2Mul2 = Muls(l2, 2)

    const uint32_t count = static_cast<uint32_t>(n);
    constexpr uint32_t VL_F = AscendC::GetVecLen() / sizeof(float);
    const uint16_t rep = AscendC::CeilDivision(count, VL_F);
    // Second Power operand starts at a data-block-aligned offset (block size from
    // GetDataBlockSizeInBytes) so its base pointer is LoadAlign/StoreAlign-legal. For
    // full tiles (count multiple of the per-block fp32 count) alignedN == count and the
    // two halves are packed back-to-back; only the last partial tile leaves a sub-block
    // unused gap (stale finite data, never read).
    constexpr uint32_t kAlign8 = static_cast<uint32_t>(AscendC::GetDataBlockSizeInBytes()) / sizeof(float);
    const uint32_t alignedN = ((count + kAlign8 - 1) / kAlign8) * kAlign8;
    __ubuf__ float* powSrcA = (__ubuf__ float*)powSrc.GetPhyAddr(); // accum_new half
    __ubuf__ float* powSrcB = powSrcA + alignedN;                   // accum half
    __ubuf__ float* powDstA = (__ubuf__ float*)powDst.GetPhyAddr(); // anp half
    __ubuf__ float* powDstB = powDstA + alignedN;                   // ap  half

    // VF1 (register-fused, pre-Power): accum_new = accum + grad*grad, and stage
    // both Power operands contiguously: accum_new -> powSrc[0..), accum -> powSrc[alignedN..).
    asc_vf_call<ApplyFtrlPreVF<float>>(powSrcA, powSrcB, (__ubuf__ float*)accum.GetPhyAddr(),
                                       (__ubuf__ float*)grad.GetPhyAddr(), count, VL_F, rep);
    PipeBarrier<PIPE_V>();

    // Fused independent Power VF (hard-constraint 2): ONE Power over the contiguous
    // [accum_new | accum] span yields [anp | ap] in powDst. src/dst non-overlapping;
    // raw accum, no abs. Elementwise, so each output is bit-identical to the former
    // two separate Power(count) calls — position/batch length do not affect a
    // Power result. Fusing halves the double-float fixed setup/fill and drops the
    // inter-Power PipeBarrier, so VEC idles less (higher vector-busy ratio).
    // Bit-exact with apply_ftrl_dag.h: DAG's Vec::Power fixes
    // config={PowerAlgo::DOUBLE_FLOAT_TECH} (double-float / higher precision); the
    // default INTRINSIC (hardware power) is the ONLY numerical divergence vs the DAG,
    // so we pin the same algorithm here. See CANN power_c310_impl.h.
    // NOTE: an INTRINSIC (single-pass hardware pow) build was measured — it meets the
    // spec tolerance (fp32 rtol 1e-4, residual max 0.20) but gives ~0% large-shape
    // speedup because large shapes are HBM-bound (7 in/out tensor streams), NOT
    // VEC-bound; the VEC-side Power cost is fully overlapped. So INTRINSIC only forfeits
    // bit-exactness for no gain — DOUBLE_FLOAT_TECH is kept.
    static constexpr AscendC::PowerConfig kPowerCfg = {AscendC::PowerAlgo::DOUBLE_FLOAT_TECH};
    // Pass the explicitly-reserved sharedTmpBuffer (host-sized via GetPowerTmpBufferFactorSize)
    // rather than letting Power implicitly PopStackBuffer from leftover UB, so the temporary
    // space is guaranteed present and sized for a single, non-chunked (peak) Power pass.
    Power<float, false, kPowerCfg>(powDst, powSrc, index, powTmpBuf_.template Get<uint8_t>(), alignedN + count);
    PipeBarrier<PIPE_V>();

    // VF2 (register-fused, post-Power): linear_new / quadratic / sign / var_new,
    // and accum_out = accum_new. anp = powDst[0..), ap = powDst[alignedN..),
    // accum_new = powSrc[0..) (Power leaves its src intact).
    asc_vf_call<ApplyFtrlPostVF<float>>((__ubuf__ float*)varOut.GetPhyAddr(), (__ubuf__ float*)accumOut.GetPhyAddr(),
                                        (__ubuf__ float*)linearOut.GetPhyAddr(), powDstA, powDstB,
                                        (__ubuf__ float*)var.GetPhyAddr(), (__ubuf__ float*)linear.GetPhyAddr(),
                                        (__ubuf__ float*)grad.GetPhyAddr(), powSrcA, lr, l1, twoL2, count, VL_F, rep);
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

    constexpr int64_t kAlignBlockF32 = static_cast<int64_t>(AscendC::GetDataBlockSizeInBytes()) / sizeof(float);
    int64_t alignedNum = ((currentNum + kAlignBlockF32 - 1) / kAlignBlockF32) * kAlignBlockF32;
    // Register VFs process the real element count and mask their own tails; Cast
    // still runs over the 32B-aligned block so the fp32 cast-buffers stay well
    // formed on partial tiles.
    int32_t count = static_cast<int32_t>(currentNum);
    int32_t na = static_cast<int32_t>(alignedNum);

    if constexpr (std::is_same_v<T, float>) {
        ComputeFp32Core(varLocal, accumLocal, linearLocal, gradLocal, varOutLocal, accumOutLocal, linearOutLocal,
                        count);
    } else {
        LocalTensor<float> varF32 = varF32Buf_.template Get<float>();
        LocalTensor<float> accumF32 = accumF32Buf_.template Get<float>();
        LocalTensor<float> linearF32 = linearF32Buf_.template Get<float>();
        LocalTensor<float> gradF32 = gradF32Buf_.template Get<float>();

        Cast(varF32, varLocal, RoundMode::CAST_NONE, na);
        Cast(accumF32, accumLocal, RoundMode::CAST_NONE, na);
        Cast(linearF32, linearLocal, RoundMode::CAST_NONE, na);
        Cast(gradF32, gradLocal, RoundMode::CAST_NONE, na);
        PipeBarrier<PIPE_V>();

        // Outputs alias the fp32 input cast-buffers; ComputeFp32Core ordering is
        // aliasing-safe (see per-step comments).
        ComputeFp32Core(varF32, accumF32, linearF32, gradF32, varF32, accumF32, linearF32, count);
        PipeBarrier<PIPE_V>();

        if constexpr (std::is_same_v<T, bfloat16_t>) {
            Cast(varOutLocal, varF32, RoundMode::CAST_ROUND, na);
            Cast(accumOutLocal, accumF32, RoundMode::CAST_ROUND, na);
            Cast(linearOutLocal, linearF32, RoundMode::CAST_ROUND, na);
        } else {
            Cast(varOutLocal, varF32, RoundMode::CAST_RINT, na);
            Cast(accumOutLocal, accumF32, RoundMode::CAST_RINT, na);
            Cast(linearOutLocal, linearF32, RoundMode::CAST_RINT, na);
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
