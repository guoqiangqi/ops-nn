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
 * \file vec_helper.h
 * \brief AIV-side half of the dav_3510 LSTM kernels: gate arithmetic and the L1 feedback edge.
 *
 * The split from cube_helper.h is by WHO ISSUES the instruction, which is how the kernels are
 * structured (`if ASCEND_IS_AIC` / `if ASCEND_IS_AIV`) -- note that UB -> L1 lives HERE despite
 * targeting L1, because CopyUbufToCbuf is AIV-issued (PIPE_MTE3).
 */
#ifndef OPS_RNN_SINGLE_LAYER_LSTM_VEC_HELPER_H
#define OPS_RNN_SINGLE_LAYER_LSTM_VEC_HELPER_H

#include "kernel_operator.h"
#include "../../inc/single_layer_lstm_gate_math.h"
#include "cube_helper.h" // NzLayout, RowStripe, CUBE_BLOCK, C0<T>()

/* 命名空间用算子全名。它们原先叫 ch / vh / sh (cube / vector / sync helper)、fwd、proj --
 * 按范式取的短名, 读起来顺, 但摆在顶层是抢地盘: 同名的 fwd::Layout 在另一份 RNN 实现里也
 * 存在过, 两者一旦被同一次编译收进来就是 struct 重定义, 而报错只会说 "redefinition of
 * struct fwd::Layout", 不会告诉你是哪两个算子撞了。仓内的同类都用全名 (LstmGradRegbase、
 * ThnnFusedLstmCellNS), 这里照办。 */
namespace SingleLayerLstmVec {

/* ---------------------------------------------------------------------------------------------
 * Recurrence feedback: UB -> L1, placing NZ column blocks BY HAND
 *
 * NOT DataCopy(l1, ub, Nd2NzParams). That overload builds a COMPACT NZ tile via TransND2NZ into a
 * stack buffer and then issues ONE flat contiguous burst
 * (dav_3510/kernel_operator_data_copy_impl.h:733-742), so its column-block stride is `nValue` and
 * dstNzC0Stride never reaches the addressing. It therefore cannot write into a column-block SLICE
 * of a larger NZ tile -- which is exactly what a feedback edge needs. It also asserts
 * GetTPipePtr() != nullptr, making it unusable in this no-TPipe style regardless.
 *
 * The flat overload goes straight to CopyUbufToCbuf with no TPipe and no staging, so the layout is
 * ours to state. Same shape either way; only the OUTER stride differs -- compact tile vs slice of a
 * bigger tile, which is why NzLayout keeps `rowsAligned` separate from `rows`.
 *
 * IS THIS A DIRECT HARDWARE PATH? Yes -- but ONLY because of the SSBUF macros. CopyUbufToCbuf
 * bottoms out in copy_ubuf_to_cbuf, a bare CCE intrinsic with no definition in the devkit, i.e. ONE
 * hardware instruction (MTE3, AIV-issued, on-chip, no GM). But DataCopyUB2L1Impl
 * (dav_3510/kernel_operator_data_copy_impl.h:579-615) has TWO branches behind that same API:
 *
 *     #if KFC_C310_SSBUF == 1 || __MIX_CORE_AIC_RATION__ != 1
 *         CopyUbufToCbuf(...)                    // one instruction, on-chip
 *     #else
 *         GM_ADDR gm = GetKfcClient()->AllocUB(...);
 *         CopyUbufToGmAlignV2(gm, src, ...);     // UB -> GM
 *         ScmDataCopyND2NZMsg(dst, gm, ...);     // ... then RPC the AIC to do GM -> L1
 *     #endif
 *
 * The kernel CMake passes -D__MIX_CORE_AIC_RATION__=2, so this takes the direct path. Drop that
 * macro and this identical source line silently becomes a GM round trip plus a cross-core RPC.
 * That is a SECOND reason the macro is load-bearing, independent of the L0C->UB drain.
 *
 * PARAMETERS -- each has exactly one job, because conflating two of them is a real bug: passing the
 * whole tile's layout makes `srcCols` come out as K instead of H, so the loop runs 6 column blocks
 * instead of 4 with the wrong srcStride. Row 0 is right and every later row wrong.
 *
 *   dstTile       geometry of the WHOLE destination L1 tile (its c0 and its parent row stride)
 *   srcCols       width of the SOURCE plane in UB -- NOT dstTile.cols
 *   dstColBlock0  first destination NZ column block to write
 *   stripe        the row range THIS core owns, and it must be the SAME stripe the drain handed it
 *                 (SingleLayerLstmCube::DrainStripe). L1 has no write arbitration, so that identity is the only
 *                 thing keeping the two AIVs off each other's bytes.
 *   srcPitch      row pitch of the source plane, in elements. 0 means "the same as srcCols", which
 *                 is the compact case every h_t feedback uses. It is a SEPARATE parameter because a
 *                 caller may own a COLUMN RANGE of a wider plane: the W_hh^T widening reads gate g
 *                 out of a [rows, 4H] slab, so its pitch is 4H while its width is H. Deriving the
 *                 pitch from srcCols there would stride by a quarter of a row and return row 0
 *                 correct with everything after it wrong -- the same failure the note above
 *                 describes for a non-multiple pitch.
 *
 * `src` is [stripe.count, srcPitch] row-major in UB, of which the first `srcCols` columns are read.
 *
 * `srcCols` MUST BE A MULTIPLE OF c0, AND THAT IS A HARDWARE CONSTRAINT, NOT A SHORTCUT.
 * cp.srcStride counts 32-BYTE BLOCKS, so the source plane's row pitch has to be a whole number of
 * them -- c0 elements is exactly 32 bytes, so pitch % c0 != 0 is not expressible at all. It cannot
 * be patched with a CeilDiv: a non-multiple pitch makes the stride wrong for EVERY row, not just
 * the last block, so row 0 comes out right and everything after it is garbage.
 *
 * The M axis has no such constraint (it is blockCount, an element count), which is the whole reason
 * the tail policy is asymmetric: BATCH is handled exactly in-kernel, while I and H are required to
 * be multiples of c0 by op_host. See the tail contract in cube_helper.h.
 * ------------------------------------------------------------------------------------------- */
template <typename T>
__aicore__ inline void FeedbackToL1(const AscendC::LocalTensor<T>& l1, const AscendC::LocalTensor<T>& src,
                                    const SingleLayerLstmCube::NzLayout& dstTile, uint32_t srcCols, uint32_t dstColBlock0,
                                    const SingleLayerLstmCube::RowStripe& stripe, uint32_t srcPitch = 0)
{
    const uint32_t c0 = dstTile.c0;
    const uint32_t pitch = (srcPitch == 0) ? srcCols : srcPitch;
    const uint32_t srcBlocks = srcCols / c0;
    const uint32_t pitchBlocks = pitch / c0;
    for (uint32_t j = 0; j < srcBlocks; ++j) {
        AscendC::DataCopyParams cp;
        cp.blockCount = static_cast<uint16_t>(stripe.count);   // one 32B block per row I own
        cp.blockLen = 1;                                       // c0 elements == 32B exactly
        cp.srcStride = static_cast<uint16_t>(pitchBlocks - 1); // skip this row's other SOURCE blocks
        cp.dstStride = 0;                                      // rows are contiguous in an NZ block
        AscendC::DataCopy(l1[dstTile.ColBlock(dstColBlock0 + j) + stripe.base * c0], src[j * c0], cp);
    }
}


/* ---------------------------------------------------------------------------------------------
 * THE DTYPE BOUNDARY, VECTOR SIDE.
 *
 * Everything this kernel computes is fp32. The caller's x, w, init_h, init_c and the eight outputs
 * may be fp16 or bf16 instead, and these three helpers are the only places the vector half crosses
 * that width. The CUBE crosses it differently and does not come through here: phase A hands its
 * narrow operands straight to Mmad, which accumulates into an fp32 L0C either way -- see
 * single_layer_lstm_proj_impl.h.
 *
 * DataCopyPad, NOT DataCopy, on the narrow side. Its length is in BYTES, so a run of `count`
 * narrow elements need not be a whole number of 32-byte blocks. Insisting that it were would raise
 * hidden_size's alignment rule from 8 to 16 for the narrow dtypes only -- a caller-visible
 * narrowing bought for nothing, since every one of these runs is contiguous.
 *
 * THE TWO DIRECTIONS ROUND DIFFERENTLY, AND THE ASYMMETRY IS NOT AN OVERSIGHT. Widening is exact,
 * so CAST_NONE names the absence of a decision. Narrowing has to choose, and CAST_NONE there
 * TRUNCATES -- a half-ulp bias on every output, in one direction, on every timestep. CAST_RINT is
 * what the rest of rnn/ narrows with (rnn/gru_grad/op_kernel/gru_grad_vector.h:85,
 * rnn/dynamic_rnn/op_kernel/LstmFP16.cpp:87).
 *
 * At fp32 all three collapse to the plain copy they wrap and the staging planes are never touched.
 * ------------------------------------------------------------------------------------------- */

/* GM (caller's width) -> UB, as fp32. `stage` is scratch and is unread at fp32. */
template <typename T>
__aicore__ inline void WidenFromGm(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<T>& stage,
                                   const AscendC::GlobalTensor<T>& gm, uint32_t count)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        AscendC::DataCopy(dst, gm, count);
    } else {
        AscendC::DataCopyExtParams cp(1, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0);
        AscendC::DataCopyPadExtParams<T> pp(true, 0, 0, 0);
        AscendC::DataCopyPad(stage, gm, cp, pp);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(dst, stage, AscendC::RoundMode::CAST_NONE, count);
    }
}

/* The plane a store should read from: `stage`, holding the narrowed values, at fp16 and bf16; `src`
 * itself at fp32, where there is nothing to narrow.
 *
 * Returning the tensor rather than storing here is what lets a CONSTANT plane be narrowed once and
 * written on many timesteps -- the zero tail of every output does exactly that, and re-narrowing a
 * constant per write would be pure vector traffic. The caller must order the Cast against its own
 * store; every caller in this operator does it with the same PipeBarrier<PIPE_ALL> it uses
 * everywhere else. */
template <typename T>
__aicore__ inline AscendC::LocalTensor<T> Narrowed(const AscendC::LocalTensor<T>& stage,
                                                   const AscendC::LocalTensor<float>& src, uint32_t count)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        (void)stage;
        (void)count;
        return src.template ReinterpretCast<T>();
    } else {
        AscendC::Cast(stage, src, AscendC::RoundMode::CAST_RINT, count);
        return stage;
    }
}

/* UB (already at the caller's width) -> GM. */
template <typename T>
__aicore__ inline void StoreToGm(const AscendC::GlobalTensor<T>& gm, const AscendC::LocalTensor<T>& src,
                                 uint32_t count)
{
    if constexpr (sizeof(T) == sizeof(float)) {
        AscendC::DataCopy(gm, src, count);
    } else {
        AscendC::DataCopyExtParams cp(1, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0);
        AscendC::DataCopyPad(gm, src, cp);
    }
}

/* ---------------------------------------------------------------------------------------------
 * A COLUMN RANGE OF A [rows, pitch] BLOCK IN GM, AGAINST A COMPACT [rows, cols] PLANE IN UB.
 *
 * These exist because the vector half is tiled on the H axis: a plane it holds is `cols` wide while
 * the GM block it came from is `pitch` wide, and the two stop being the same number the moment H is
 * chunked. Every gate plane, history slot and output tile in this operator is one of these.
 *
 * cols MUST BE A MULTIPLE OF 8, which every chunk here is: nChunk is a multiple of 16 and the tail
 * is hidden_size minus a multiple of 16, with hidden_size a multiple of 8. At fp32 that makes every
 * row length and every gap a whole number of 32-byte blocks, which is what DataCopyParams states
 * them in.
 * ------------------------------------------------------------------------------------------- */
__aicore__ inline void LoadStripe(const AscendC::LocalTensor<float>& dst, const AscendC::GlobalTensor<float>& gm,
                                  uint32_t rows, uint32_t cols, uint32_t pitch)
{
    /* ONE BURST WHEN THE CHUNK IS THE WHOLE ROW, which is the common case: at hidden_size up to 128
     * there is a single column chunk and this whole family degenerates to the flat copies that were
     * here before the H axis was tiled. Expressing it as `rows` bursts of zero stride is not the
     * same instruction and was measured 3% slower end to end on T=32 B=64 I=128 H=128. */
    if (cols == pitch) {
        AscendC::DataCopy(dst, gm, rows * cols);
        return;
    }
    AscendC::DataCopyParams cp;
    cp.blockCount = static_cast<uint16_t>(rows);
    cp.blockLen = static_cast<uint16_t>(cols * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = static_cast<uint16_t>((pitch - cols) * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.dstStride = 0;
    AscendC::DataCopy(dst, gm, cp);
}

__aicore__ inline void StoreStripe(const AscendC::GlobalTensor<float>& gm, const AscendC::LocalTensor<float>& src,
                                   uint32_t rows, uint32_t cols, uint32_t pitch)
{
    if (cols == pitch) {
        AscendC::DataCopy(gm, src, rows * cols); // see LoadStripe
        return;
    }
    AscendC::DataCopyParams cp;
    cp.blockCount = static_cast<uint16_t>(rows);
    cp.blockLen = static_cast<uint16_t>(cols * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = 0;
    cp.dstStride = static_cast<uint16_t>((pitch - cols) * sizeof(float) / AscendC::ONE_BLK_SIZE);
    AscendC::DataCopy(gm, src, cp);
}

/* The mirror of StoreStripeNarrowed: read a column range at the caller's width and widen it.
 * Same two arms, same reason -- see below. GM-side gaps are in BYTES here and UB-side gaps in
 * 32-byte blocks, which is the opposite assignment from the store; both are the hardware's. */
template <typename T>
__aicore__ inline void LoadStripeWidened(const AscendC::LocalTensor<float>& dst,
                                         const AscendC::LocalTensor<T>& stage,
                                         const AscendC::GlobalTensor<T>& gm, uint32_t rows, uint32_t cols,
                                         uint32_t pitch)
{
    constexpr uint32_t NARROW_ROW_ALIGN = AscendC::ONE_BLK_SIZE / 2;
    if constexpr (sizeof(T) == sizeof(float)) {
        (void)stage;
        LoadStripe(dst, gm.template ReinterpretCast<float>(), rows, cols, pitch);
    } else if (cols == pitch) {
        WidenFromGm<T>(dst, stage, gm, rows * cols); // one burst -- see LoadStripe
    } else if (cols % NARROW_ROW_ALIGN == 0) {
        AscendC::DataCopyExtParams cp(static_cast<uint16_t>(rows), cols * static_cast<uint32_t>(sizeof(T)),
                                      (pitch - cols) * static_cast<uint32_t>(sizeof(T)), 0, 0);
        AscendC::DataCopyPadExtParams<T> pp(true, 0, 0, 0);
        AscendC::DataCopyPad(stage, gm, cp, pp);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(dst, stage, AscendC::RoundMode::CAST_NONE, rows * cols);
    } else {
        AscendC::DataCopyExtParams cp(1, cols * static_cast<uint32_t>(sizeof(T)), 0, 0, 0);
        AscendC::DataCopyPadExtParams<T> pp(true, 0, 0, 0);
        for (uint32_t r = 0; r < rows; ++r) {
            AscendC::DataCopyPad(stage, gm[r * pitch], cp, pp);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(dst[r * cols], stage, AscendC::RoundMode::CAST_NONE, cols);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

/* The same store at the caller's width: narrow `src` through `stage`, then write the column range.
 *
 * WHY THE TWO ARMS, AND WHY THE SLOW ONE IS NOT AVOIDABLE. DataCopyPad states the UB-side gap
 * between rows in 32-BYTE BLOCKS, so it can only skip a row of `cols` 2-byte elements when cols is
 * a multiple of 16 -- and hidden_size is only guaranteed a multiple of 8, so the LAST column chunk
 * can be exactly 8 short of that. Its rows then go one at a time, each narrowed into the staging
 * plane at offset 0 so both the fp32 source (cols*4 is a multiple of 32) and the narrow source (the
 * plane's own base) are aligned. Only the instruction count differs between the arms; the bytes
 * written are the same. At fp32 `Narrowed` hands back `src` itself and this is one plain store. */
template <typename T>
__aicore__ inline void StoreStripeNarrowed(const AscendC::GlobalTensor<T>& gm,
                                           const AscendC::LocalTensor<T>& stage,
                                           const AscendC::LocalTensor<float>& src, uint32_t rows, uint32_t cols,
                                           uint32_t pitch)
{
    constexpr uint32_t NARROW_ROW_ALIGN = AscendC::ONE_BLK_SIZE / 2; // 16 two-byte elements per block
    if constexpr (sizeof(T) == sizeof(float)) {
        (void)stage;
        StoreStripe(gm.template ReinterpretCast<float>(), src, rows, cols, pitch);
    } else if (cols == pitch) {
        const AscendC::LocalTensor<T> n = Narrowed<T>(stage, src, rows * cols);
        AscendC::PipeBarrier<PIPE_ALL>();
        StoreToGm<T>(gm, n, rows * cols); // one burst -- see LoadStripe
    } else if (cols % NARROW_ROW_ALIGN == 0) {
        const AscendC::LocalTensor<T> n = Narrowed<T>(stage, src, rows * cols);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams cp(static_cast<uint16_t>(rows), cols * static_cast<uint32_t>(sizeof(T)), 0,
                                      (pitch - cols) * static_cast<uint32_t>(sizeof(T)), 0);
        AscendC::DataCopyPad(gm, n, cp);
    } else {
        for (uint32_t r = 0; r < rows; ++r) {
            const AscendC::LocalTensor<T> n = Narrowed<T>(stage, src[r * cols], cols);
            AscendC::PipeBarrier<PIPE_ALL>();
            StoreToGm<T>(gm[r * pitch], n, cols);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

} // namespace SingleLayerLstmVec

#endif // OPS_RNN_SINGLE_LAYER_LSTM_VEC_HELPER_H
