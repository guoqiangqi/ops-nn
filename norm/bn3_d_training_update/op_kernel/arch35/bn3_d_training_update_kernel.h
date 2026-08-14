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
 * \file bn3_d_training_update_kernel.h
 * \brief
 */
#ifndef BN3_D_TRAINING_UPDATE_KERNEL_H
#define BN3_D_TRAINING_UPDATE_KERNEL_H

#pragma once

// MulAddDstVF (__simd_vf__ body) + VfMulAddDst (asc_vf_call<> wrapper) live in
// the top-level op_kernel header; this arch35 file includes it and uses
// VfMulAddDst for the fused y = x*mult + add update (DESIGN §5.5).
#include "../bn3_d_training_update_kernel.h"

#include "kernel_operator.h"
#include "bn3_d_training_update_tiling_struct.h"  // BN3DTrainingUpdateTilingData<RANK>
#include "bn3_d_training_update_struct.h"         // ASCENDC_TPL_* (RANK template)

template <typename T, int64_t RANK>
class BN3DTrainingUpdateKernel {
    static constexpr int64_t ND = (RANK <= 5) ? RANK : 5;
    // Segment-B slot indices shared with Process() (UB_MULT=2, UB_ADD=3).
    static constexpr int UB_SLOT_MULT = 2;
    static constexpr int UB_SLOT_ADD  = 3;

    AscendC::TPipe pipe_;
    const BN3DTrainingUpdateTilingData<RANK>* td_;
    AscendC::GlobalTensor<T>     gmIn_[kMaxInputSlots];   // 7 GM inputs (user dtype view)
    AscendC::GlobalTensor<float> gmInF_[kMaxInputSlots];  // 7 GM inputs (fp32 view for stats)
    AscendC::GlobalTensor<T>     gmOut_[kMaxOutputSlots]; // 5 GM outputs (y is user dtype)
    AscendC::GlobalTensor<float> gmOutF_[kMaxOutputSlots];// stats outputs are fp32
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_[kPhysNodes];
    AscendC::MultiCopyParams<T, ND>     nddmaParamsT_[kMaxInputSlots];
    AscendC::MultiCopyParams<float, ND> nddmaParamsF_[kMaxInputSlots];
    int64_t nddma_dims_;

public:
    __aicore__ inline void Init(GM_ADDR inputs[kMaxInputSlots],
                                GM_ADDR outputs[kMaxOutputSlots],
                                GM_ADDR workspace,
                                const BN3DTrainingUpdateTilingData<RANK>* td);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInBrcF(const int64_t* coord, int inputIdx,
                                      int slot, int64_t a_i_seg);
    __aicore__ inline void CopyInBrcT(const int64_t* coord, int inputIdx,
                                      int slot, int64_t a_i_seg);
    __aicore__ inline void CopyOutOneF(const int64_t* coord, int outputIdx,
                                       int slot, int64_t a_i_seg);
    __aicore__ inline void CopyOutOneT(const int64_t* coord, int outputIdx,
                                       int slot, int64_t a_i_seg);
    // Per-block NDDMA CopyIn of C fp32 elements from a (C,) stat input at GM
    // offset `gmOff` into UB slot[0..C-1]. Used by segment-B's per-block loop to
    // avoid UB-side unaligned reads (the only safe way to read C-element chunks
    // from a dense UB tile when C is not a multiple of 8 for fp32).
    __aicore__ inline void CopyInStatBlock(int inputIdx, int slot, int64_t gmOff);
    // Per-block CopyOut of C fp32 elements from UB slot[0..C-1] to GM offset.
    __aicore__ inline void CopyOutStatBlock(int outputIdx, int slot, int64_t gmOff);
    // Per-block CopyIn of C user-dtype elements from gmIn_[inputIdx] at gmOff
    // into UB slot[0..C-1]. Used for FP16/BF16 x tile (blockLen=C*sizeof(T)).
    __aicore__ inline void CopyInXBlockT(int slot, int64_t gmOff);
    // Per-block CopyOut of C user-dtype elements from UB slot[0..C-1] to gmOut_[OUT_Y].
    __aicore__ inline void CopyOutYBlockT(int64_t gmOff, int slot);
    // Per-spatial-point strided gather of C fp32 elements from gmInF_[inputIdx]
    // starting at gmOff, with srcStride=srcStrideElems between consecutive
    // channels. Used to gather one spatial point's C scattered channel values
    // (NCHW layout) into a compact UB[0..C-1]. When srcStrideElems==1, this
    // degenerates to a compact C-contiguous read (NHWC layout).
    // Per-spatial-point strided gather of C user-dtype elements (T) — for
    // fp32 (T=float) this reads directly into UB_X; the old fp32-only
    // CopyInXPointGatherF was removed because its instantiation trips a
    // bisheng clang ICE (exit 139) in the CCE frontend.
    __aicore__ inline void CopyInXPointGatherT(int inputIdx, int slot,
                                               int64_t gmOff, int64_t srcStrideElems);
    // Per-spatial-point strided scatter of C fp32 elements from UB slot[0..C-1]
    // to gmOutF_[outputIdx] starting at gmOff, with dstStride=dstStrideElems
    // between consecutive channels (NCHW). Pattern-selecting DataCopyPad:
    //   dstStrideElems==1              → compact C-contiguous write (NHWC/HW==1);
    //   (dstStrideElems-1)*4 % 32 == 0 → per-element blocks (Pattern A, HW==49);
    //   otherwise                      → per-element loop (defensive fallback).
    __aicore__ inline void CopyOutYPointScatterF(int outputIdx, int slot,
                                                 int64_t gmOff, int64_t dstStrideElems);
    // Per-spatial-point strided scatter of C user-dtype elements (T).
    __aicore__ inline void CopyOutYPointScatterT(int64_t gmOff, int slot,
                                                 int64_t dstStrideElems);
    // Grouped NDDMA gather: reads [C][G] elements, element (c,g) ← gmOff + g +
    // c*chanStride (G consecutive spatial points of channel c). UB layout is
    // [C][G] (channel c at c*G). Used by the grouped segment-B path.
    // (No fp32-only variant: the removed CopyInXGroupGatherF instantiation
    // trips a bisheng clang ICE, exit 139; T=float covers fp32.)
    __aicore__ inline void CopyInXGroupGatherT(int inputIdx, int slot,
                                               int64_t gmOff, int64_t chanStride,
                                               int64_t C, int64_t G);
    // Grouped DataCopyPad scatter: writes [C][G] elements, element (c,g) →
    // gmOff + g + c*chanStride. blockLen = G*sizeof(float) = 32B per channel
    // block; dstStride = (chanStride-G)*sizeof(float) is a 32B multiple
    // because the G-selection condition guarantees chanStride % G == 0.
    __aicore__ inline void CopyOutYGroupScatterF(int outputIdx, int slot,
                                                 int64_t gmOff, int64_t chanStride,
                                                 int64_t C, int64_t G);
    __aicore__ inline void CopyOutYGroupScatterT(int64_t gmOff, int slot,
                                                 int64_t chanStride,
                                                 int64_t C, int64_t G);
    // Builds channel-broadcast [C][G] fp32 buffers mult_b / add_b at
    // UB_MULT/UB_ADD slots + C*G elements (leaves mult[C]/add[C] at [0,C)
    // untouched). Reads each channel value via S-pipe GetValue (a full
    // PipeBarrier<PIPE_ALL> before the loop makes the V-pipe staging visible)
    // and replicates it G times with Duplicate.
    __aicore__ inline void BuildBroadcastGroup(int64_t C, int64_t G,
                                               int64_t offB);
};

// ============================================================
// Scheduling helpers (adapted from adam, renamed to avoid clashes)
// ============================================================
__aicore__ inline void Bn3dGetCoreRange(int64_t core_id, int64_t num_cores,
                                        int64_t total_tiles, int64_t tiles_main,
                                        int64_t cores_tail, int64_t& start, int64_t& end)
{
    if (num_cores <= 0) { start = 0; end = 0; return; }
    if (core_id < cores_tail) {
        start = core_id * (tiles_main + 1);
        end   = start + tiles_main + 1;
    } else {
        start = cores_tail * (tiles_main + 1) + (core_id - cores_tail) * tiles_main;
        end   = start + tiles_main;
    }
}

__aicore__ inline int64_t Bn3dGetUBSplitRange(int64_t a_o_off, int64_t a_o,
                                              int64_t a_i, int64_t a_i_tail)
{
    return (a_o_off == a_o - 1) ? a_i_tail : a_i;
}

__aicore__ inline bool Bn3dFlatToEffectiveCoord(int64_t flat,
                                                const int64_t* max_bro_shape,
                                                int64_t rank, int64_t split_axis,
                                                int64_t a_i, int64_t a_o,
                                                int64_t* eff_coord)
{
    for (int64_t d = 0; d < rank; d++) eff_coord[d] = 0;
    int64_t a_o_off = flat % a_o;
    int64_t outer   = flat / a_o;
    for (int64_t d = split_axis - 1; d >= 0; d--) {
        eff_coord[d] = outer % max_bro_shape[d];
        outer /= max_bro_shape[d];
    }
    eff_coord[split_axis] = a_o_off * a_i;
    return true;
}

__aicore__ inline int64_t Bn3dCalcOffset(const int64_t* eff_coord,
                                         const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++) offset += eff_coord[d] * strides[d];
    return offset;
}

__aicore__ inline int64_t Bn3dCalcTransferCount(const int64_t* normal_shape,
                                                int64_t rank, int64_t split_axis,
                                                int64_t a_i_seg)
{
    int64_t split_elems = (normal_shape[split_axis] == 1) ? 1 : a_i_seg;
    int64_t inner_elems = 1;
    for (int64_t d = split_axis + 1; d < rank; d++)
        inner_elems *= normal_shape[d];
    return split_elems * inner_elems;
}

// ============================================================
// Init
// ============================================================
template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::Init(
    GM_ADDR inputs[kMaxInputSlots], GM_ADDR outputs[kMaxOutputSlots],
    GM_ADDR workspace,
    const BN3DTrainingUpdateTilingData<RANK>* td)
{
    td_ = td;
    (void)workspace;  // no per-core workspace scratch needed (segment B uses UB only)
    for (int i = 0; i < kMaxInputSlots; i++) {
        gmIn_[i].SetGlobalBuffer((__gm__ T*)inputs[i]);
        gmInF_[i].SetGlobalBuffer((__gm__ float*)inputs[i]);
    }
    for (int i = 0; i < kMaxOutputSlots; i++) {
        gmOut_[i].SetGlobalBuffer((__gm__ T*)outputs[i]);
        gmOutF_[i].SetGlobalBuffer((__gm__ float*)outputs[i]);
    }

    for (int i = 0; i < kPhysNodes; i++)
        pipe_.InitBuffer(buf_[i], td_->per_buf_bytes);

    const int64_t* dstShape = td_->max_bro_shape;
    int64_t k = td_->split.axis;
    nddma_dims_ = (RANK - k <= ND) ? (RANK - k) : ND;
    for (int inp = 0; inp < kMaxInputSlots; inp++) {
        int64_t inner = 1;
        int64_t nd = 0;
        for (int64_t d = RANK - 1; d >= k && nd < ND; d--) {
            int64_t sz = (d == k) ? 0 : dstShape[d];
            nddmaParamsT_[inp].loopInfo.loopSize[nd]      = sz;
            nddmaParamsT_[inp].loopInfo.loopSrcStride[nd] = td_->input_strides[inp][d];
            nddmaParamsT_[inp].loopInfo.loopDstStride[nd] = inner;
            nddmaParamsT_[inp].loopInfo.loopLpSize[nd]    = 0;
            nddmaParamsT_[inp].loopInfo.loopRpSize[nd]    = 0;
            nddmaParamsF_[inp].loopInfo.loopSize[nd]      = sz;
            nddmaParamsF_[inp].loopInfo.loopSrcStride[nd] = td_->input_strides[inp][d];
            nddmaParamsF_[inp].loopInfo.loopDstStride[nd] = inner;
            nddmaParamsF_[inp].loopInfo.loopLpSize[nd]    = 0;
            nddmaParamsF_[inp].loopInfo.loopRpSize[nd]    = 0;
            inner *= (d == k) ? td_->split.a_i : dstShape[d];
            nd++;
        }
        for (; nd < ND; nd++) {
            nddmaParamsT_[inp].loopInfo.loopSize[nd]      = 1;
            nddmaParamsT_[inp].loopInfo.loopSrcStride[nd] = 0;
            nddmaParamsT_[inp].loopInfo.loopDstStride[nd] = inner;
            nddmaParamsT_[inp].loopInfo.loopLpSize[nd]    = 0;
            nddmaParamsT_[inp].loopInfo.loopRpSize[nd]    = 0;
            nddmaParamsF_[inp].loopInfo.loopSize[nd]      = 1;
            nddmaParamsF_[inp].loopInfo.loopSrcStride[nd] = 0;
            nddmaParamsF_[inp].loopInfo.loopDstStride[nd] = inner;
            nddmaParamsF_[inp].loopInfo.loopLpSize[nd]    = 0;
            nddmaParamsF_[inp].loopInfo.loopRpSize[nd]    = 0;
        }
    }
}

// ============================================================
// CopyInBrcF / CopyInBrcT — NDDMA GM→UB (broadcast via stride=0)
// ============================================================
template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::CopyInBrcF(
    const int64_t* coord, int inputIdx, int slot, int64_t a_i_seg)
{
    int64_t k = td_->split.axis;
    int64_t off = Bn3dCalcOffset(coord, td_->input_strides[inputIdx], RANK);
    auto params = nddmaParamsF_[inputIdx];
    int64_t k_nd = RANK - 1 - k;
    int64_t inner = 1;
    for (int64_t nd = 0; nd < ND; nd++) {
        if (nd == k_nd) params.loopInfo.loopSize[nd] = a_i_seg;
        params.loopInfo.loopDstStride[nd] = inner;
        inner *= params.loopInfo.loopSize[nd];
    }
    // Cap the broadcast volume to the slot capacity (per_buf_bytes fp32).
    // Segment A only consumes the first C elements at the slot base (the nd0
    // block), and every other loop is a src-broadcast repeat (loopSrcStride
    // = 0), so shrinking whole outer repeats to 1 is lossless. Without this,
    // the inner dims alone can exceed the slot (MC-large-NDHWC fp16:
    // 64·16·16·1 = 16384 fp32 = 64 KiB > 52416B) → MTE2-UB-OOB (errcode 82).
    const int64_t maxVol = td_->per_buf_bytes / 4;
    while (inner > maxVol) {
        int64_t vol = 1;
        bool shrunk = false;
        for (int64_t nd = 0; nd < ND; nd++) {
            if (!shrunk && nd >= 1 && params.loopInfo.loopSize[nd] > 1) {
                params.loopInfo.loopSize[nd] = 1;
                shrunk = true;
            }
            vol *= params.loopInfo.loopSize[nd];
        }
        inner = vol;
        if (!shrunk) break;
    }
    // Recompute dst strides for the shrunk loop sizes.
    inner = 1;
    for (int64_t nd = 0; nd < ND; nd++) {
        params.loopInfo.loopDstStride[nd] = inner;
        inner *= params.loopInfo.loopSize[nd];
    }
    static constexpr AscendC::NdDmaConfig cfg = {false, AscendC::NdDmaConfig::unsetPad,
                                                 AscendC::NdDmaConfig::unsetPad, false};
    if constexpr (RANK <= 5) {
        AscendC::DataCopy<float, ND, cfg>(buf_[slot].Get<float>(),
                                          gmInF_[inputIdx][off], params);
    }
}

template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::CopyInBrcT(
    const int64_t* coord, int inputIdx, int slot, int64_t a_i_seg)
{
    int64_t k = td_->split.axis;
    int64_t off = Bn3dCalcOffset(coord, td_->input_strides[inputIdx], RANK);
    auto params = nddmaParamsT_[inputIdx];
    int64_t k_nd = RANK - 1 - k;
    int64_t inner = 1;
    for (int64_t nd = 0; nd < ND; nd++) {
        if (nd == k_nd) params.loopInfo.loopSize[nd] = a_i_seg;
        params.loopInfo.loopDstStride[nd] = inner;
        inner *= params.loopInfo.loopSize[nd];
    }
    static constexpr AscendC::NdDmaConfig cfg = {false, AscendC::NdDmaConfig::unsetPad,
                                                 AscendC::NdDmaConfig::unsetPad, false};
    if constexpr (RANK <= 5) {
        AscendC::DataCopy<T, ND, cfg>(buf_[slot].Get<T>(),
                                      gmIn_[inputIdx][off], params);
    }
}

// ============================================================
// CopyOutOneF / CopyOutOneT — DataCopyPad UB→GM
// ============================================================
template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::CopyOutOneF(
    const int64_t* coord, int outputIdx, int slot, int64_t a_i_seg)
{
    int64_t off = Bn3dCalcOffset(coord, td_->output_strides[outputIdx], RANK);
    int64_t cnt = Bn3dCalcTransferCount(td_->output_shapes[outputIdx],
                                        RANK, td_->split.axis, a_i_seg);
    AscendC::DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen   = cnt * sizeof(float);
    extParams.srcStride  = 0;
    extParams.dstStride  = 0;
    AscendC::DataCopyPad(gmOutF_[outputIdx][off], buf_[slot].Get<float>(), extParams);
}

template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::CopyOutOneT(
    const int64_t* coord, int outputIdx, int slot, int64_t a_i_seg)
{
    int64_t off = Bn3dCalcOffset(coord, td_->output_strides[outputIdx], RANK);
    int64_t cnt = Bn3dCalcTransferCount(td_->output_shapes[outputIdx],
                                        RANK, td_->split.axis, a_i_seg);
    AscendC::DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen   = cnt * sizeof(T);
    extParams.srcStride  = 0;
    extParams.dstStride  = 0;
    AscendC::DataCopyPad(gmOut_[outputIdx][off], buf_[slot].Get<T>(), extParams);
}

// ============================================================
// CopyInStatBlock / CopyOutStatBlock — per-block NDDMA helpers for segment B
//   Reads C fp32 elements from gmInF_[inputIdx] + gmOff into UB slot[0..C-1].
//   Writes C fp32 elements from UB slot[0..C-1] to gmOutF_[outputIdx] + gmOff.
//   Uses simple DataCopyExtParams (1 block, blockLen=C*4 bytes); GM is byte-
//   addressable so non-32B-aligned GM offsets are fine, and UB src/dst is at the
//   slot base (32B-aligned). Avoids UB-side unaligned access entirely.
// ============================================================
template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::CopyInStatBlock(
    int inputIdx, int slot, int64_t gmOff)
{
    const int64_t C = td_->C;
    AscendC::DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen   = static_cast<uint32_t>(C * sizeof(float));
    extParams.srcStride  = 0;
    extParams.dstStride  = 0;
    AscendC::DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
    AscendC::DataCopyPad(buf_[slot].Get<float>(), gmInF_[inputIdx][gmOff], extParams, padParams);
}

template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::CopyOutStatBlock(
    int outputIdx, int slot, int64_t gmOff)
{
    const int64_t C = td_->C;
    AscendC::DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen   = static_cast<uint32_t>(C * sizeof(float));
    extParams.srcStride  = 0;
    extParams.dstStride  = 0;
    AscendC::DataCopyPad(gmOutF_[outputIdx][gmOff], buf_[slot].Get<float>(), extParams);
}

template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::CopyInXBlockT(
    int slot, int64_t gmOff)
{
    const int64_t C = td_->C;
    AscendC::DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen   = static_cast<uint32_t>(C * sizeof(T));
    extParams.srcStride  = 0;
    extParams.dstStride  = 0;
    AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    AscendC::DataCopyPad(buf_[slot].Get<T>(), gmIn_[0][gmOff], extParams, padParams);  // IN_X=0
}

template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::CopyOutYBlockT(
    int64_t gmOff, int slot)
{
    const int64_t C = td_->C;
    AscendC::DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen   = static_cast<uint32_t>(C * sizeof(T));
    extParams.srcStride  = 0;
    extParams.dstStride  = 0;
    AscendC::DataCopyPad(gmOut_[0][gmOff], buf_[slot].Get<T>(), extParams);  // OUT_Y=0
}

// ============================================================
// CopyInXPointGatherT — NDDMA strided gather
//   Reads C channel values of ONE spatial point from GM (which may be NCHW-
//   dense, so consecutive channels are srcStrideElems elements apart) into
//   compact UB slot[0..C-1]. Uses NDDMA DataCopy<T,2,cfg> with element-level
//   loopSrcStride (dim0 = C channels, srcStride = channel gap, dstStride=1),
//   which the MTE engine walks at element granularity — no 32B-alignment
//   requirement on the GM-side stride (the DataCopyPad byte-stride form broke
//   for non-32B-multiple strides like (H*W-1)*sizeof(T), reading the same
//   element for every channel). When srcStrideElems==1 (NHWC, channels
//   contiguous) this degenerates to a compact C-element read.
//
//   NDDMA stride-broadcast pattern per DESIGN-BRANCH-0.md §5 (CopyInBrc).
//   ND=2 (one dummy dim1) — ND=1 trips a bisheng clang ICE (exit 139); the
//   former fp32-only CopyInXPointGatherF (DataCopy<float,4>) also ICEs the
//   CCE frontend when instantiated, so fp32 reuses this T-gather (T=float).
// ============================================================
template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::CopyInXPointGatherT(
    int inputIdx, int slot, int64_t gmOff, int64_t srcStrideElems)
{
    const int64_t C = td_->C;
    AscendC::MultiCopyParams<T, 2> params;
    params.loopInfo.loopSize[0]      = C;
    params.loopInfo.loopSrcStride[0] = srcStrideElems;
    params.loopInfo.loopDstStride[0] = 1;
    params.loopInfo.loopLpSize[0]    = 0;
    params.loopInfo.loopRpSize[0]    = 0;
    params.loopInfo.loopSize[1]      = 1;
    params.loopInfo.loopSrcStride[1] = 0;
    params.loopInfo.loopDstStride[1] = C;
    params.loopInfo.loopLpSize[1]    = 0;
    params.loopInfo.loopRpSize[1]    = 0;
    static constexpr AscendC::NdDmaConfig cfg = {false, AscendC::NdDmaConfig::unsetPad,
                                                 AscendC::NdDmaConfig::unsetPad, false};
    AscendC::DataCopy<T, 2, cfg>(buf_[slot].Get<T>(),
                                 gmIn_[inputIdx][gmOff], params);
}

// ============================================================
// CopyOutYPointScatterF / CopyOutYPointScatterT — pattern-selecting DataCopyPad
//   Writes C channel values of ONE spatial point from compact UB slot[0..C-1]
//   to GM (which may be NCHW-dense, so consecutive channels land dstStrideElems
//   elements apart). NDDMA UB→GM does not exist in this CANN release, so the
//   write uses DataCopyPad (MTE3, direct GM store — coherent across cores) with
//   a per-point pattern:
//     dstStrideElems==1 → compact: 1 block of C elements (NHWC / HW==1).
//     otherwise         → per-element blocks via PaddingMode::Compact
//                         (blockLen=sizeof(T), srcStride=0, dstStride=gap):
//                         one batched MTE3 transfer writes the C strided GM
//                         positions (the UB source stays compact at the slot
//                         base — the old S-pipe SetValue element loop is gone).
// ============================================================
template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::CopyOutYPointScatterF(
    int outputIdx, int slot, int64_t gmOff, int64_t dstStrideElems)
{
    const int64_t C = td_->C;
    AscendC::DataCopyExtParams ext;
    if (dstStrideElems == 1) {
        ext.blockCount = 1;
        ext.blockLen   = static_cast<uint32_t>(C * sizeof(float));
        ext.srcStride  = 0;
        ext.dstStride  = 0;
        AscendC::DataCopyPad(gmOutF_[outputIdx][gmOff], buf_[slot].Get<float>(), ext);
    } else {
        // Per-element blocks via DataCopyPad + PaddingMode::Compact: each block
        // carries one channel value (sizeof(T) bytes) and the hardware writes
        // only the valid bytes, so the C strided GM positions are updated
        // without the S-pipe SetValue (slow, and its L1 write-back caused the
        // cross-core 64B-line clobber).
        AscendC::DataCopyExtParams ext;
        ext.blockCount = static_cast<uint16_t>(C);
        ext.blockLen   = static_cast<uint32_t>(sizeof(float));
        ext.srcStride  = 0;
        ext.dstStride  = static_cast<uint32_t>((dstStrideElems - 1) * sizeof(float));
        AscendC::DataCopyPad<float, AscendC::PaddingMode::Compact>(
            gmOutF_[outputIdx][gmOff], buf_[slot].Get<float>(), ext);
    }
}

template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::CopyOutYPointScatterT(
    int64_t gmOff, int slot, int64_t dstStrideElems)
{
    const int64_t C = td_->C;
    AscendC::DataCopyExtParams ext;
    if (dstStrideElems == 1) {
        ext.blockCount = 1;
        ext.blockLen   = static_cast<uint32_t>(C * sizeof(T));
        ext.srcStride  = 0;
        ext.dstStride  = 0;
        AscendC::DataCopyPad(gmOut_[0][gmOff], buf_[slot].Get<T>(), ext);  // OUT_Y=0
    } else {
        // Per-element blocks via DataCopyPad + PaddingMode::Compact (MTE3
        // engine): each block carries one channel value (sizeof(T) bytes) and
        // the hardware writes only the valid bytes, so the C strided GM
        // positions are updated in one batched MTE3 transfer instead of the
        // S-pipe SetValue element loop (slow, and its L1 write-back caused
        // cross-core 64B-line clobber). bf16 uses the identical form as
        // fp16 — the earlier "bf16 C>=512 Compact writes wrong / chunking
        // doesn't help" observation was a symptom of the MTE3_MTE2 drain bug
        // (now fixed: drain keyed on sCount), not a blockCount hardware
        // limit: blockCount ∈ [0, 4095] per the DataCopyPad_UBToGM doc and
        // fp16 C=1024 single-call transfers pass all 750 ST.
        ext.blockCount = static_cast<uint16_t>(C);
        ext.blockLen   = static_cast<uint32_t>(sizeof(T));
        ext.srcStride  = 0;
        ext.dstStride  = static_cast<uint32_t>((dstStrideElems - 1) * sizeof(T));
        AscendC::DataCopyPad<T, AscendC::PaddingMode::Compact>(
            gmOut_[0][gmOff], buf_[slot].Get<T>(), ext);  // OUT_Y=0
    }
}

// ============================================================
// CopyInXGroupGatherT — grouped NDDMA gather
//   Reads [C][G] elements: element (c,g) ← gmOff + g + c*chanStride. This is
//   the 2D NDDMA form of the per-point gather — dim0 walks the G consecutive
//   spatial points (srcStride=1), dim1 walks the C channels (srcStride=
//   chanStride). UB dst layout is [C][G] (channel c at c*G), matching the
//   grouped VF + scatter. NDDMA (GM→UB) strides are element-level, so no
//   32B alignment is required on the GM side.
// ============================================================
//   (No fp32-only CopyInXGroupGatherF: its DataCopy<float,4> instantiation
//   trips a bisheng clang ICE, exit 139; fp32 reuses this T-gather (T=float).)
// ============================================================
template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::CopyInXGroupGatherT(
    int inputIdx, int slot, int64_t gmOff, int64_t chanStride, int64_t C, int64_t G)
{
    AscendC::MultiCopyParams<T, 2> params;
    params.loopInfo.loopSize[0]      = G;
    params.loopInfo.loopSrcStride[0] = 1;
    params.loopInfo.loopDstStride[0] = 1;
    params.loopInfo.loopLpSize[0]    = 0;
    params.loopInfo.loopRpSize[0]    = 0;
    params.loopInfo.loopSize[1]      = C;
    params.loopInfo.loopSrcStride[1] = chanStride;
    params.loopInfo.loopDstStride[1] = G;
    params.loopInfo.loopLpSize[1]    = 0;
    params.loopInfo.loopRpSize[1]    = 0;
    static constexpr AscendC::NdDmaConfig cfg = {false, AscendC::NdDmaConfig::unsetPad,
                                                 AscendC::NdDmaConfig::unsetPad, false};
    AscendC::DataCopy<T, 2, cfg>(buf_[slot].Get<T>(),
                                 gmIn_[inputIdx][gmOff], params);
}

// ============================================================
// CopyOutYGroupScatterF / CopyOutYGroupScatterT — grouped DataCopyPad scatter
//   Writes [C][G] elements: element (c,g) → gmOff + g + c*chanStride. Each
//   channel's G elements are contiguous (blockLen = G*sizeof(T) = 32B), so the
//   C blocks differ only by dstStride = (chanStride - G)*sizeof(T) bytes —
//   always a 32B multiple because the G-selection condition guarantees
//   chanStride % G == 0. UB src is [C][G]-contiguous (srcStride = 0).
// ============================================================
template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::CopyOutYGroupScatterF(
    int outputIdx, int slot, int64_t gmOff, int64_t chanStride, int64_t C, int64_t G)
{
    AscendC::DataCopyExtParams ext;
    ext.blockCount = static_cast<uint16_t>(C);
    ext.blockLen   = static_cast<uint32_t>(G * sizeof(float));
    ext.srcStride  = 0;
    ext.dstStride  = static_cast<uint32_t>((chanStride - G) * sizeof(float));
    AscendC::DataCopyPad(gmOutF_[outputIdx][gmOff], buf_[slot].Get<float>(), ext);
}

template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::CopyOutYGroupScatterT(
    int64_t gmOff, int slot, int64_t chanStride, int64_t C, int64_t G)
{
    AscendC::DataCopyExtParams ext;
    ext.blockCount = static_cast<uint16_t>(C);
    ext.blockLen   = static_cast<uint32_t>(G * sizeof(T));
    ext.srcStride  = 0;
    ext.dstStride  = static_cast<uint32_t>((chanStride - G) * sizeof(T));
    AscendC::DataCopyPad(gmOut_[0][gmOff], buf_[slot].Get<T>(), ext);  // OUT_Y=0
}

// ============================================================
// BuildBroadcastGroup — mult_b / add_b [C][G] broadcast buffers
//   Builds mult_b[c*G+g] = mult[c] and add_b[c*G+g] = add[c] at element offset
//   offB = C*G within the UB_MULT / UB_ADD slots, so the C-element mult[C]/
//   add[C] sources at [0..C) are untouched (offB >= C*G >= C). Per channel:
//   S-pipe GetValue reads the scalar, V-pipe Duplicate replicates it G times.
//   A full PipeBarrier<PIPE_ALL> before the loop makes the segment-A V-pipe
//   staging of mult/add visible to the scalar reads; a PipeBarrier<PIPE_V>
//   after the loop orders the Duplicates before the VF reads them.
// ============================================================
template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::BuildBroadcastGroup(
    int64_t C, int64_t G, int64_t offB)
{
    AscendC::PipeBarrier<PIPE_ALL>();
    for (int64_t c = 0; c < C; ++c) {
        const float mv = buf_[UB_SLOT_MULT].Get<float>().GetValue(static_cast<uint32_t>(c));
        AscendC::Duplicate(buf_[UB_SLOT_MULT].Get<float>()[static_cast<uint32_t>(offB + c * G)],
                           mv, static_cast<int32_t>(G));
        const float av = buf_[UB_SLOT_ADD].Get<float>().GetValue(static_cast<uint32_t>(c));
        AscendC::Duplicate(buf_[UB_SLOT_ADD].Get<float>()[static_cast<uint32_t>(offB + c * G)],
                           av, static_cast<int32_t>(G));
    }
    AscendC::PipeBarrier<PIPE_V>();
}

// ============================================================
// Process — Segment A (once) + Segment B (per tile)
// ============================================================
template <typename T, int64_t RANK>
__aicore__ inline void BN3DTrainingUpdateKernel<T, RANK>::Process()
{
    constexpr bool kIsFp32 = std::is_same_v<T, float>;

    int32_t evMTE2toV    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
    int32_t evVtoMTE2    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2));
    int32_t evVtoMTE3    = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
    int32_t evMTE3toMTE2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
    // All y writes go through MTE3 DataCopyPad (per-point Compact /
    // grouped 32B blocks / compact C-contiguous), which stores to GM
    // directly — no S-pipe SetValue and no core-L1 write-back involvement,
    // so cross-core 64B-line conflicts cannot arise from stale L1 lines.

    int64_t start = 0, end = 0;
    // Schedule against the ACTUAL block count, not the host's num_cores: the
    // runtime may launch fewer blocks than num_cores (MC-large fp32: 40 tiles
    // but blockDim=32 → tiles 32..39 had no core), and with more blocks than
    // total_tiles the tail cores must exit early (MC-large fp16: 24 tiles).
    Bn3dGetCoreRange(AscendC::GetBlockIdx(), AscendC::GetBlockNum(),
                     td_->multicore.total_tiles, td_->multicore.tiles_main,
                     td_->multicore.cores_tail, start, end);
    if (start >= td_->multicore.total_tiles) return;
    if (end > td_->multicore.total_tiles) end = td_->multicore.total_tiles;
    if (end <= start) return;

    // UB slot map.
    //   Segment A: UB0..UB4 used as scratch for stats chain.
    //   Segment B:
    //     UB0 (UB_Y):    y tile (count_tile fp32) — CopyOut at tile end.
    //     UB1 (UB_X):    x tile (count_tile fp32) — CopyIn once.
    //     UB2 (UB_MULT): mult[C] fp32 (32B-aligned) — preserved across blocks.
    //     UB3 (UB_ADD):  add[C] fp32 (32B-aligned) — preserved across blocks.
    //     UB4 (UB_WORK): src0_block + dst_block, both 32B-aligned sub-buffers:
    //                    src0_block at UB4[0..C-1]      (offset 0, 32B-aligned)
    //                    dst_block  at UB4[C_pad..C_pad+C-1] (offset C_pad*4 = 32B for fp32)
    //                    where C_pad = 8 (32B / sizeof(fp32)).
    constexpr int UB0 = 0, UB1 = 1, UB2 = 2, UB3 = 3, UB4 = 4;
    constexpr int UB_Y    = UB0;
    constexpr int UB_X    = UB1;
    constexpr int UB_MULT = UB2;
    constexpr int UB_ADD  = UB3;
    constexpr int UB_WORK = UB4;
    constexpr int64_t C_PAD_FP32 = 8;   // 32B / sizeof(fp32)
    constexpr int IN_X = 0, IN_SUM = 1, IN_SQ = 2, IN_SCALE = 3, IN_OFFSET = 4,
                  IN_MEAN = 5, IN_VAR = 6;
    constexpr int OUT_Y = 0, OUT_MEAN = 1, OUT_VAR = 2, OUT_BM = 3, OUT_BV = 4;

    int64_t inner_count = 1;
    for (int64_t d = td_->split.axis + 1; d < RANK; d++)
        inner_count *= td_->max_bro_shape[d];
    const int64_t C = td_->C;
    const uint32_t Cu = static_cast<uint32_t>(C);
    // Segment-A stat broadcasts (CopyInBrcF) fill a_i_seg × inner_count fp32
    // elements in one slot. The tiling may pick a_i_seg so large (fp16
    // MC-large: 12 × 1792 = 21504 elems = 86016B) that it overflows the slot
    // (52416B) → UB OOB (errcode 82). Cap the broadcast to what fits; the V
    // chain only reads [0..C), which lies in the first segment, so capping
    // the split-axis loop is lossless.
    const int64_t statCapElems = td_->per_buf_bytes / (4 * inner_count);
    const int64_t statCap = (statCapElems < 1) ? 1 : statCapElems;

    int64_t coord[8] = {};
    for (int64_t flat = start; flat < end; flat++) {
        int64_t a_i_seg = Bn3dGetUBSplitRange(flat % td_->split.a_o, td_->split.a_o,
                                              td_->split.a_i, td_->split.a_i_tail);
        const int64_t a_i_seg_stat = (a_i_seg > statCap) ? statCap : a_i_seg;
        int64_t count_tile = a_i_seg * inner_count;
        Bn3dFlatToEffectiveCoord(flat, td_->max_bro_shape, RANK,
                                 td_->split.axis, td_->split.a_i, td_->split.a_o, coord);

        if (flat != start)
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);

        if (flat == start) {
            // ═══════ Segment A: (C,) statistics chain (fp32), once ═══════
            // ── S_A1: batch_mean = sum * num_rec  →  UB1 ──
            CopyInBrcF(coord, IN_SUM, UB0, a_i_seg_stat);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Muls(buf_[UB1].Get<float>(), buf_[UB0].Get<float>(),
                          td_->num_rec, C);                              // batch_mean UB1

            // ── S_A2: sq*num_rec - bm^2 = save_variance  →  UB4 ──
            // WAR(UB0): V reads UB0 (batch_mean source) → MTE2 overwrites UB0.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            CopyInBrcF(coord, IN_SQ, UB0, a_i_seg_stat);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Muls(buf_[UB2].Get<float>(), buf_[UB0].Get<float>(),
                          td_->num_rec, C);                              // sq*num_rec UB2
            AscendC::Mul(buf_[UB3].Get<float>(), buf_[UB1].Get<float>(),
                         buf_[UB1].Get<float>(), C);                     // bm^2 UB3
            AscendC::Sub(buf_[UB4].Get<float>(), buf_[UB2].Get<float>(),
                         buf_[UB3].Get<float>(), C);                     // save_variance UB4

            // ── S_A3: inv_std = 1/sqrt(save_var + epsilon)  →  UB3 ──
            // Reproduce the numpy golden's exact two-step rounding sequence
            // (sqrt then divide, both correctly rounded):
            //   r   = RN(sqrt(x))   (SqrtAlgo::PRECISION_0ULP_FTZ_FALSE —
            //                        plain vsqrt is NOT correctly rounded,
            //                        ~14% of channels land 1 ULP off)
            //   inv = RN(1 / r)     (DivAlgo::PRECISION_0ULP_FTZ_FALSE —
            //                        register-only IEEE-754 division)
            // With both 0-ULP the whole fp32 chain (inv_std → multiplier →
            // addend → y = x*mult + add) becomes bit-identical to the numpy
            // golden, which stat_rel_err requires at y≈0 cancellation points
            // (1 ULP in inv_std otherwise blows up mare at y≈0).
            // The register-level 0-ULP Div instantiation trips a bisheng
            // clang ICE (exit 139) in the __simd_vf__ context, and any VF
            // call in S_A3 breaks the segment-B VF (y = addend only), so
            // this must stay on the buffer level.
            AscendC::Adds(buf_[UB2].Get<float>(), buf_[UB4].Get<float>(),
                          td_->epsilon, C);
            static constexpr AscendC::SqrtConfig sqrt0Ulp = {AscendC::SqrtAlgo::PRECISION_0ULP_FTZ_FALSE};
            AscendC::Sqrt<float, sqrt0Ulp>(buf_[UB2].Get<float>(),
                                           buf_[UB2].Get<float>(), C);       // r = RN(sqrt(var+eps)) UB2
            AscendC::Duplicate(buf_[UB3].Get<float>(), 1.0f, C);             // ones → UB3
            static constexpr AscendC::DivConfig div0Ulp = {AscendC::DivAlgo::PRECISION_0ULP_FTZ_FALSE};
            AscendC::Div<float, div0Ulp>(buf_[UB3].Get<float>(),
                                         buf_[UB3].Get<float>(), buf_[UB2].Get<float>(), C);  // inv_std UB3

            // ── S_A4: multiplier = scale * inv_std  →  UB3 (will become UB_MULT for seg B) ──
            // WAR(UB0): V reads UB0 (S_A2 Muls reads square_sum) → MTE2 overwrites
            // UB0 with scale. The MTE2/V pipes run asynchronously: the scale DMA can
            // overtake the V-pipe's square_sum read, silently substituting scale for
            // square_sum in save_variance → wrong inv_std/multiplier → y corruption
            // (data/timing dependent). Guard mirrors S_A5/S_A7/S_A8 — the previous
            // "V finished" assumption is invalid across async pipes.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            CopyInBrcF(coord, IN_SCALE, UB0, a_i_seg_stat);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Mul(buf_[UB3].Get<float>(), buf_[UB0].Get<float>(),
                         buf_[UB3].Get<float>(), C);                      // multiplier UB3

            // ── S_A5: addend = offset - multiplier*batch_mean  →  UB0 (will become UB_ADD for seg B) ──
            // WAR(UB0): V reads UB0 (scale source) → MTE2 overwrites UB0.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            CopyInBrcF(coord, IN_OFFSET, UB0, a_i_seg_stat);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Mul(buf_[UB2].Get<float>(), buf_[UB3].Get<float>(),
                         buf_[UB1].Get<float>(), C);                      // mult*bm temp UB2
            AscendC::Sub(buf_[UB0].Get<float>(), buf_[UB0].Get<float>(),
                         buf_[UB2].Get<float>(), C);                      // addend UB0

            // ── S_A6: unbiased_var = save_var * bessel_scaler  →  UB2 ──
            AscendC::Muls(buf_[UB2].Get<float>(), buf_[UB4].Get<float>(),
                          td_->bessel_scaler, C);                        // unbiased_var UB2

            // ── S_A7: mean_out = mean*(1-f) + bm*f  →  UB4 ──
            // WAR(UB4): V reads UB4 (save_var source) → MTE2 overwrites UB4.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            CopyInBrcF(coord, IN_MEAN, UB4, a_i_seg_stat);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Muls(buf_[UB4].Get<float>(), buf_[UB4].Get<float>(),
                          td_->one_minus_factor, C);                     // mean*(1-f) UB4
            AscendC::Muls(buf_[UB1].Get<float>(), buf_[UB1].Get<float>(),
                          td_->factor, C);                               // bm*factor UB1
            AscendC::Add(buf_[UB4].Get<float>(), buf_[UB4].Get<float>(),
                         buf_[UB1].Get<float>(), C);                     // mean_out UB4

            // ── S_A8: variance_out = var*(1-f) + uv*f  →  UB1 ──
            // WAR(UB1): V reads UB1 (bm*factor) → MTE2 overwrites UB1.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            CopyInBrcF(coord, IN_VAR, UB1, a_i_seg_stat);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Muls(buf_[UB1].Get<float>(), buf_[UB1].Get<float>(),
                          td_->one_minus_factor, C);                     // var*(1-f) UB1
            AscendC::Muls(buf_[UB2].Get<float>(), buf_[UB2].Get<float>(),
                          td_->factor, C);                               // uv*factor UB2
            AscendC::Add(buf_[UB1].Get<float>(), buf_[UB1].Get<float>(),
                         buf_[UB2].Get<float>(), C);                     // variance_out UB1

            // CopyOut mean_out / variance_out.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            CopyOutOneF(coord, OUT_MEAN, UB4, C);
            CopyOutOneF(coord, OUT_VAR,  UB1, C);

            // ── batch_mean CopyOut: re-derive from sum  →  UB1 ──
            // (mean_out / variance_out MTE3 must finish before we reuse UB slots.)
            // Use UB1 for batch_mean (overwrites variance_out source — already CopyOut'd).
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            CopyInBrcF(coord, IN_SUM, UB1, a_i_seg_stat);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Muls(buf_[UB1].Get<float>(), buf_[UB1].Get<float>(),
                          td_->num_rec, C);                              // batch_mean UB1
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            CopyOutOneF(coord, OUT_BM, UB1, C);

            // ── batch_variance CopyOut: biased save_variance  →  UB1 ──
            // Recompute save_variance from square_sum (overwrites UB1/UB4; mult(UB3)
            // and add(UB0) are preserved because we'll stage them AFTER this).
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            CopyInBrcF(coord, IN_SUM, UB4, a_i_seg_stat);                            // re-fetch sum → UB4 (batch_mean src)
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Muls(buf_[UB4].Get<float>(), buf_[UB4].Get<float>(),
                          td_->num_rec, C);                              // batch_mean UB4
            CopyInBrcF(coord, IN_SQ, UB1, a_i_seg_stat);                            // re-fetch sq → UB1
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Muls(buf_[UB1].Get<float>(), buf_[UB1].Get<float>(),
                          td_->num_rec, C);                              // sq*num_rec UB1
            AscendC::Mul(buf_[UB2].Get<float>(), buf_[UB4].Get<float>(),
                         buf_[UB4].Get<float>(), C);                     // bm^2 UB2  (UB2 free now)
            AscendC::Sub(buf_[UB1].Get<float>(), buf_[UB1].Get<float>(),
                         buf_[UB2].Get<float>(), C);                     // save_variance UB1
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            CopyOutOneF(coord, OUT_BV, UB1, C);

            // ── Stage mult(UB3) → UB_MULT(UB2), add(UB0) → UB_ADD(UB3) for segment B ──
            // Both are C-element fp32 vectors at 32B-aligned slot bases. Stage them
            // AFTER all segment-A stat CopyOuts so segment B sees consistent values.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
            AscendC::Adds(buf_[UB_MULT].Get<float>(), buf_[UB3].Get<float>(),
                          0.0f, C);                                      // mult(UB3) → UB_MULT(UB2)
            AscendC::Adds(buf_[UB_ADD].Get<float>(),  buf_[UB0].Get<float>(),
                          0.0f, C);                                      // add(UB0)  → UB_ADD(UB3)
        }

        // ═══════ Segment B: y = x · mult + add  (per-spatial-point VF) ═══════
        //
        // Channel GM stride (consecutive-channel gap in caller's dense layout).
        // = H*W for NCHW, = 1 for NHWC. Comes from ByOrigin host strides.
        // G selection: when BOTH the channel stride and this tile's spatial
        // point count are multiples of G0 = 32/elem_bytes, process G0 spatial
        // points per DMA (grouped path, [C][G] UB tiles); otherwise fall back
        // to the per-point path (compact NHWC/HW==1, Pattern A HW==49, or the
        // per-element fallback inside the scatter). The host a_i adjustment
        // (tiling_branch0.cpp) guarantees MC-large-NCHW lands on G0 > 1.
        if (count_tile > 0) {
            const int64_t chanStrideX = td_->input_strides[IN_X][RANK - 1];
            const int64_t chanStrideY = td_->output_strides[OUT_Y][RANK - 1];
            const int64_t nSpatial = count_tile / C;   // spatial points in this tile
            const int64_t G0 = 32 / static_cast<int64_t>(sizeof(T));
            // The grouped path builds [C][G] mult_b/add_b broadcast buffers at
            // slot offset offB = C*G → 2*C*G fp32 elements total. Guard against
            // overflowing the per-buf slot (52416B = 13104 fp32): NCHW C=1024
            // (e.g. 2·1024·16·8) with G=8 needs 16384 → fall back to the
            // per-point path instead of corrupting the UB slots.
            const int64_t slotElems = td_->per_buf_bytes / 4;
            // Conservative G selection: if any tile of the row must run
            // per-point (a_i_tail % G0 != 0), use per-point for ALL tiles of
            // the row. Originally this avoided mixing S-pipe SetValue stores
            // with grouped MTE3 stores on shared 64B lines (case00070); with
            // SetValue gone both paths are MTE3 and could mix freely, so this
            // condition is a candidate for future relaxation.
            const int64_t G = ((chanStrideY % G0) == 0 && (nSpatial % G0) == 0 &&
                               (td_->split.a_i_tail % G0) == 0 &&
                               (2 * C * G0) <= slotElems) ? G0 : 1;
            const int64_t k = td_->split.axis;

            if (G > 1) {
                // ─── Grouped path: G consecutive spatial points per iteration ───
                const int64_t offB = C * G;                    // broadcast buffer offset (elements)
                int64_t sp = 1;
                for (int64_t d = 1; d < RANK - 1; ++d) sp *= td_->max_bro_shape[d];
                const int64_t tileBaseX = Bn3dCalcOffset(coord, td_->input_strides[IN_X], RANK);
                const int64_t tileBaseY = Bn3dCalcOffset(coord, td_->output_strides[OUT_Y], RANK);

                BuildBroadcastGroup(C, G, offB);               // mult_b / add_b

                const int64_t numGroups = nSpatial / G;
                for (int64_t g = 0; g < numGroups; ++g) {
                    const int64_t p0 = g * G;
                    int64_t off0 = p0;
                    if (k == 0) {
                        off0 = (p0 / sp) * td_->input_strides[IN_X][0] + (p0 % sp);
                    }
                    const int64_t gmOffX = tileBaseX + off0;
                    const int64_t gmOffY = tileBaseY + off0;

                    // 1. Gather x_b[C][G] (fp32 → UB_X directly via T-gather with
                    //    T=float — the F-gather instantiation trips a bisheng clang
                    //    ICE (exit 139); <T> → UB_WORK then Cast).
                    if constexpr (kIsFp32) {
                        CopyInXGroupGatherT(IN_X, UB_X, gmOffX, chanStrideX, C, G);
                    } else {
                        CopyInXGroupGatherT(IN_X, UB_WORK, gmOffX, chanStrideX, C, G);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
                    if constexpr (!kIsFp32) {
                        AscendC::Cast(buf_[UB_X].Get<float>(), buf_[UB_WORK].Get<T>(),
                                      AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(C * G));
                        AscendC::PipeBarrier<PIPE_V>();
                    }

                    // 2. Seed y_b with add_b, then VF y_b = x_b*mult_b + y_b.
                    AscendC::Adds(buf_[UB_Y].Get<float>(),
                                  buf_[UB_ADD].Get<float>()[static_cast<uint32_t>(offB)], 0.0f,
                                  static_cast<uint32_t>(C * G));
                    AscendC::PipeBarrier<PIPE_V>();
                    VfMulAddDst<float>(
                        (__ubuf__ float*)buf_[UB_Y].Get<float>().GetPhyAddr(),
                        (__ubuf__ float*)buf_[UB_X].Get<float>().GetPhyAddr(),
                        (__ubuf__ float*)buf_[UB_MULT].Get<float>()[static_cast<uint32_t>(offB)].GetPhyAddr(),
                        static_cast<uint32_t>(C * G));
                    AscendC::PipeBarrier<PIPE_V>();

                    // 3. Stage result for scatter (fp32: copy UB_Y → UB_WORK;
                    //    fp16/bf16: Cast y_fp32 → y<T>).
                    if constexpr (kIsFp32) {
                        AscendC::Adds(buf_[UB_WORK].Get<float>(), buf_[UB_Y].Get<float>(),
                                      0.0f, static_cast<uint32_t>(C * G));
                        AscendC::PipeBarrier<PIPE_V>();
                    } else {
                        AscendC::Cast(buf_[UB_WORK].Get<T>(), buf_[UB_Y].Get<float>(),
                                      AscendC::RoundMode::CAST_ROUND, static_cast<uint32_t>(C * G));
                        AscendC::PipeBarrier<PIPE_V>();
                    }

                    // 4. Scatter y_b[C][G] → GM (blockLen = G*s = 32B per channel).
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
                    if constexpr (kIsFp32) {
                        CopyOutYGroupScatterF(OUT_Y, UB_WORK, gmOffY, chanStrideY, C, G);
                    } else {
                        CopyOutYGroupScatterT(gmOffY, UB_WORK, chanStrideY, C, G);
                    }
                    // Drain MTE3 so the next iteration's MTE2 can overwrite
                    // UB_WORK/UB_X (V_MTE3 already ordered V before MTE3).
                    if (g != numGroups - 1) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
                    }
                }
            } else {
                // ─── Per-point path: one spatial point per iteration ───
                // Whole-n remap (perf, not correctness): the dseg-0 tile of
                // each n processes the WHOLE n (all inner spatial points);
                // other dsegs skip. Long contiguous loops avoid per-tile
                // drain bubbles (measured: (64,512,128,16) fp16 is ~25%
                // faster with the remap). The remap serializes each n onto
                // one core, so it is applied only when that cannot reduce
                // parallelism: N >= blockDim keeps every core busy on a
                // dseg-0 tile, while N < blockDim would idle cores — then
                // every tile processes its own segment in parallel instead
                // (safe: all scatters are MTE3 DataCopyPad, coherent across
                // cores; the SetValue L1 write-back that originally forced
                // this serialization is gone).
                const bool scalarScatter = (k == 1) && (chanStrideY != 1) &&
                    (static_cast<int64_t>(AscendC::GetBlockNum()) <= td_->max_bro_shape[0]);
                int64_t sCount = nSpatial;
                int64_t pcoord[8] = {};
                for (int64_t d = 0; d < RANK; ++d) pcoord[d] = coord[d];
                if (scalarScatter) {
                    if (flat % td_->split.a_o == 0) {
                        int64_t fullSpatial = 1;
                        for (int64_t d = 1; d < RANK - 1; ++d)
                            fullSpatial *= td_->max_bro_shape[d];
                        if ((fullSpatial * C) % 16 == 0) {
                            sCount = fullSpatial;
                            for (int64_t d = 1; d < RANK; ++d) pcoord[d] = 0;
                        }
                    } else {
                        sCount = 0;   // whole n handled by the dseg-0 tile
                    }
                }

                for (int64_t s = 0; s < sCount; ++s) {
                    // GM base offset for this spatial point's channel-0 element.
                    const int64_t gmOffX = Bn3dCalcOffset(pcoord, td_->input_strides[IN_X], RANK);
                    const int64_t gmOffY = Bn3dCalcOffset(pcoord, td_->output_strides[OUT_Y], RANK);

                    // 1. Gather C channel values of spatial point s (fp32 uses the
                    //    T-gather with T=float → UB_X directly; the F-gather
                    //    instantiation trips a bisheng clang ICE, exit 139).
                    if constexpr (kIsFp32) {
                        CopyInXPointGatherT(IN_X, UB_X, gmOffX, chanStrideX);
                    } else {
                        CopyInXPointGatherT(IN_X, UB_WORK, gmOffX, chanStrideX);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);

                    // 2. [non-fp32] Cast x<T> → x_fp32 at UB_X.
                    if constexpr (!kIsFp32) {
                        AscendC::Cast(buf_[UB_X].Get<float>(),
                                      buf_[UB_WORK].Get<T>(),
                                      AscendC::RoundMode::CAST_NONE, C);
                        AscendC::PipeBarrier<PIPE_V>();
                    }

                    // 3. y_fp32 (UB_Y) = x_fp32 (UB_X) * mult + add (VF, S_B4):
                    //    seed dst(UB_Y) with add, then dst = src0*src1 + dst.
                    AscendC::Adds(buf_[UB_Y].Get<float>(),
                                  buf_[UB_ADD].Get<float>(), 0.0f, C);   // dst seed = add
                    AscendC::PipeBarrier<PIPE_V>();
                    VfMulAddDst<float>(
                        (__ubuf__ float*)buf_[UB_Y].Get<float>().GetPhyAddr(),
                        (__ubuf__ float*)buf_[UB_X].Get<float>().GetPhyAddr(),
                        (__ubuf__ float*)buf_[UB_MULT].Get<float>().GetPhyAddr(),
                        Cu);
                    AscendC::PipeBarrier<PIPE_V>();

                    // 4. Stage result for CopyOut.
                    if constexpr (kIsFp32) {
                        AscendC::Adds(buf_[UB_WORK].Get<float>(),
                                      buf_[UB_Y].Get<float>(), 0.0f, C);
                        AscendC::PipeBarrier<PIPE_V>();
                    } else {
                        AscendC::Cast(buf_[UB_WORK].Get<T>(),
                                      buf_[UB_Y].Get<float>(),
                                      AscendC::RoundMode::CAST_ROUND, C);
                        AscendC::PipeBarrier<PIPE_V>();
                    }

                    // 5. Scatter C result values → GM y at spatial point s (MTE3).
                    // The V_MTE3 event orders the Cast/Adds (V) before the
                    // DataCopyPad reads UB_WORK via the MTE3 port; the former
                    // PIPE_ALL here was only needed by the S-pipe GetValue in
                    // the removed SetValue scatter.
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
                    if constexpr (kIsFp32) {
                        CopyOutYPointScatterF(OUT_Y, UB_WORK, gmOffY, chanStrideY);

                    } else {
                        CopyOutYPointScatterT(gmOffY, UB_WORK, chanStrideY);
                    }
                    // Drain MTE3 so next iteration's MTE2 can overwrite UB_WORK/UB_X.
                    // Draining at the loop boundary must key on the actual loop
                    // length (sCount): draining early lets the next gather race
                    // the current VF/Cast (case00020/00067).
                    if (s != sCount - 1) {
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
                    }

                    // Advance pcoord to next spatial point (channel-last spatial
                    // order: increment innermost spatial axis, carry outward).
                    {
                        int64_t carry = 1;
                        for (int64_t d = RANK - 2; d >= k && carry; --d) {
                            pcoord[d] += carry;
                            if (pcoord[d] >= td_->max_bro_shape[d]) {
                                pcoord[d] = 0;  // wrap (shouldn't exceed within a tile)
                                carry = 1;
                            } else {
                                carry = 0;
                            }
                        }
                    }
                }
            }
        }


        if (flat != end - 1)
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
    }

}

#endif  // BN3_D_TRAINING_UPDATE_KERNEL_H
