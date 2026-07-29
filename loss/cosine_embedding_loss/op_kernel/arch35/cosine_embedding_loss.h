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
 * \file cosine_embedding_loss.h
 * \brief CosineEmbeddingLoss arch35 (DAV_3510) RegBase kernel.
 *
 * Per-row reduce over the feature dim D, then a fully vectorized branch/combine:
 *
 *   dot_r = sum_j x1[r,j]*x2[r,j]      s1_r = sum_j x1[r,j]^2     s2_r = sum_j x2[r,j]^2
 *   cos_r = dot_r / max(sqrt(s1_r)*sqrt(s2_r), eps)
 *   ind_pos = (t_r + 1)/2   ind_neg = (1 - t_r)/2        (t_r in {+1,-1})
 *   L_r     = ind_pos*(1 - cos_r) + ind_neg*max(0, cos_r - margin)
 *   y = L                    (reduction "none")
 *     = sum_r L_r            (reduction "sum",  atomic-add across cores)
 *     = sum_r L_r / N        (reduction "mean", per-element scaled by 1/N then atomic-add)
 *
 * Design notes (RegBase / arch35):
 *   - Rows are split across AIV cores; each core owns a contiguous [rowBase, rowBase+rows) slice.
 *   - A UB tile holds ubTileRows rows of [dAlign] fp32 lanes; dAlign is block(32B)-aligned so the
 *     DataCopyPad rightPadding stays < blockElems (skill common-issues A1) and the padded tail is 0,
 *     which is the additive identity for all three sums -> ReduceSum count = D is exact.
 *   - Only the three per-row ReduceSum calls loop over rows; the cos/branch/combine math is vectorized
 *     across the whole tile.  Compute is carried in fp32 (PromoteT); the output tensor is fp32.
 */
#ifndef OPS_LOSS_COSINE_EMBEDDING_LOSS_H_
#define OPS_LOSS_COSINE_EMBEDDING_LOSS_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "cosine_embedding_loss_tiling_data.h"

namespace NsCosineEmbeddingLoss {
using namespace AscendC;

constexpr uint32_t kBlockBytes = 32;
constexpr int64_t kRepF32 = 64; // fp32 elements per 256B vector repeat (VL)

template <typename T>
class CosineEmbeddingLossKernel {
public:
    __aicore__ inline CosineEmbeddingLossKernel() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR target, GM_ADDR y, GM_ADDR workspace,
                                const CosineEmbeddingLossTilingData* td, TPipe* pipe)
    {
        td_ = td;
        pipe_ = pipe;
        blockIdx_ = static_cast<int64_t>(GetBlockIdx());

        // per-core row range
        rowBase_ = blockIdx_ * td_->rowsPerCore;
        if (blockIdx_ >= td_->usedCoreNum) {
            rows_ = 0;
        } else if (blockIdx_ == td_->usedCoreNum - 1) {
            rows_ = td_->tailRows;
        } else {
            rows_ = td_->rowsPerCore;
        }

        x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x1));
        x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x2));
        tgtGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(target));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        (void)workspace;

        const int64_t g = td_->ubTileRows;
        const int64_t dA = td_->dAlign;
        // double-buffered load queues sized for one tile
        pipe_->InitBuffer(inX1Que_, kBufNum, g * dA * sizeof(T));
        pipe_->InitBuffer(inX2Que_, kBufNum, g * dA * sizeof(T));
        pipe_->InitBuffer(inTgtQue_, kBufNum, AlignUp(g * static_cast<int64_t>(sizeof(T)), kBlockBytes));
        pipe_->InitBuffer(outQue_, kBufNum, AlignUp(g * static_cast<int64_t>(sizeof(float)), kBlockBytes));
        // fp32 compute scratch
        pipe_->InitBuffer(x1fBuf_, g * dA * sizeof(float));
        pipe_->InitBuffer(x2fBuf_, g * dA * sizeof(float));
        pipe_->InitBuffer(prodBuf_, g * dA * sizeof(float));
        pipe_->InitBuffer(sqBuf_, g * dA * sizeof(float));
        // dot/s1/s2 are per-row ReduceSum destinations written at offset r. For count > VL(64)
        // ReduceSum stores ceil(count/VL) partials into the dst region, so the last row would
        // write past a g-sized buffer -> pad by one VL to keep those trailing writes in-bounds.
        const int64_t redDstElems = g + kRepF32;
        pipe_->InitBuffer(dotBuf_, AlignUp(redDstElems * sizeof(float), kBlockBytes));
        pipe_->InitBuffer(s1Buf_, AlignUp(redDstElems * sizeof(float), kBlockBytes));
        pipe_->InitBuffer(s2Buf_, AlignUp(redDstElems * sizeof(float), kBlockBytes));
        pipe_->InitBuffer(tgtfBuf_, AlignUp(g * sizeof(float), kBlockBytes));
        pipe_->InitBuffer(tmpBuf_, AlignUp(g * sizeof(float), kBlockBytes));
        pipe_->InitBuffer(accBuf_, kBlockBytes);                  // scalar accumulator (sum/mean)
        pipe_->InitBuffer(tileSumBuf_, kBlockBytes);              // per-tile reduce result
        pipe_->InitBuffer(redWork_, 2 * kRepF32 * sizeof(float)); // tile-reduce work (>= 2*VL, skill A2)
        pipe_->InitBuffer(reduceTmpBuf_, td_->reduceTmpBytes);    // shared by the sequential AR reductions
    }

    __aicore__ inline void Process()
    {
        const int64_t g = td_->ubTileRows;
        if (td_->reduction != 0) {
            // single-core reduction (tiling puts all rows on core 0); accumulate in UB.
            LocalTensor<float> acc = accBuf_.Get<float>();
            Duplicate(acc, 0.0f, 1);
            PipeBarrier<PIPE_V>();
        }
        for (int64_t off = 0; off < rows_; off += g) {
            const int64_t cur = (rows_ - off) < g ? (rows_ - off) : g;
            ProcessTile(rowBase_ + off, cur);
        }
        if (td_->reduction == 0) {
            return; // "none" writes its rows directly in ProcessTile
        }
        // write the scalar accumulator to y[0] via the proven copy-out queue (no cross-core).
        LocalTensor<float> acc = accBuf_.Get<float>();
        LocalTensor<float> outL = outQue_.AllocTensor<float>();
        DataCopy(outL, acc, static_cast<int32_t>(kBlockBytes / sizeof(float)));
        outQue_.EnQue(outL);
        outL = outQue_.DeQue<float>();
        DataCopyExtParams cpo{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(yGm_[0], outL, cpo);
        outQue_.FreeTensor(outL);
    }

private:
    static constexpr int32_t kBufNum = 2;

    __aicore__ inline void ProcessTile(int64_t rowStart, int64_t cur)
    {
        const int64_t d = td_->d;
        const int64_t dA = td_->dAlign;

        // ---- CopyIn x1, x2: one row per DataCopyPad into a dA-pitched UB tile.
        // Per-row load avoids the fragile inter-row dstStride (which would need
        // (dA-d)*sizeof(T) to be a 32B multiple); rightPadding zero-fills each row's
        // final block, and the reduce only reads [0, d) so any lanes in [d, dA) are unread.
        LocalTensor<T> x1L = inX1Que_.AllocTensor<T>();
        LocalTensor<T> x2L = inX2Que_.AllocTensor<T>();
        DataCopyExtParams cp{1, static_cast<uint32_t>(d * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>(BlockPadElems(d)), static_cast<T>(0)};
        for (int64_t r = 0; r < cur; ++r) {
            DataCopyPad(x1L[r * dA], x1Gm_[(rowStart + r) * d], cp, pad);
            DataCopyPad(x2L[r * dA], x2Gm_[(rowStart + r) * d], cp, pad);
        }
        inX1Que_.EnQue(x1L);
        inX2Que_.EnQue(x2L);
        x1L = inX1Que_.DeQue<T>();
        x2L = inX2Que_.DeQue<T>();

        // ---- CopyIn target (cur rows) ----
        LocalTensor<T> tgtL = inTgtQue_.AllocTensor<T>();
        DataCopyExtParams cpt{1, static_cast<uint32_t>(cur * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padt{true, 0, static_cast<uint8_t>(BlockPadElems(cur)), static_cast<T>(0)};
        DataCopyPad(tgtL, tgtGm_[rowStart], cpt, padt);
        inTgtQue_.EnQue(tgtL);
        tgtL = inTgtQue_.DeQue<T>();

        // ---- promote to fp32 ----
        LocalTensor<float> x1f = x1fBuf_.Get<float>();
        LocalTensor<float> x2f = x2fBuf_.Get<float>();
        LocalTensor<float> tgtf = tgtfBuf_.Get<float>();
        CastToF32(x1f, x1L, cur * dA);
        CastToF32(x2f, x2L, cur * dA);
        CastToF32(tgtf, tgtL, cur);
        inX1Que_.FreeTensor(x1L);
        inX2Que_.FreeTensor(x2L);
        inTgtQue_.FreeTensor(tgtL);

        // ---- prod / squares (whole tile) ----
        LocalTensor<float> prod = prodBuf_.Get<float>();
        LocalTensor<float> sq = sqBuf_.Get<float>();
        LocalTensor<float> dotV = dotBuf_.Get<float>();
        LocalTensor<float> s1V = s1Buf_.Get<float>();
        LocalTensor<float> s2V = s2Buf_.Get<float>();
        LocalTensor<uint8_t> reduceTmp = reduceTmpBuf_.Get<uint8_t>();

        // Reduce all `cur` rows along D in ONE AR-pattern ReduceSum call each (src=[cur, dA]
        // reduced over the inner dA -> [cur]). This is the proven multi-repeat-safe path
        // (euclidean_norm); a per-row loop of the 4-arg ReduceSum crashes for D>VL (>64).
        // The padded lanes [d, dA) of each row are zeroed first so the inner sum is exact.
        ZeroRowPad(x1f, cur, d, dA);
        ZeroRowPad(x2f, cur, d, dA);
        PipeBarrier<PIPE_V>();
        uint32_t shp[2] = {static_cast<uint32_t>(cur), static_cast<uint32_t>(dA)};
        Mul(prod, x1f, x2f, static_cast<int32_t>(cur * dA));
        PipeBarrier<PIPE_V>();
        ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(dotV, prod, reduceTmp, shp, true);
        PipeBarrier<PIPE_V>();
        Mul(sq, x1f, x1f, static_cast<int32_t>(cur * dA));
        PipeBarrier<PIPE_V>();
        ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(s1V, sq, reduceTmp, shp, true);
        PipeBarrier<PIPE_V>();
        Mul(sq, x2f, x2f, static_cast<int32_t>(cur * dA));
        PipeBarrier<PIPE_V>();
        ReduceSum<float, AscendC::Pattern::Reduce::AR, false>(s2V, sq, reduceTmp, shp, true);
        PipeBarrier<PIPE_V>();

        // ---- vectorized cos + branch + combine over cur rows (A2/A3 legacy semantics) ----
        // denom = sqrt(sum(x1^2)+eps) * sqrt(sum(x2^2)+eps), eps=1e-12 added INSIDE each
        // magnitude (no outer clamp) -- matches ops_legacy/cosine_embedding_loss.py.
        LocalTensor<float> tmp = tmpBuf_.Get<float>(); // reused scratch
        const int32_t n = static_cast<int32_t>(cur);
        Adds(s1V, s1V, td_->eps, n); // sum(x1^2) + eps
        Adds(s2V, s2V, td_->eps, n); // sum(x2^2) + eps
        PipeBarrier<PIPE_V>();
        Sqrt(s1V, s1V, n);
        Sqrt(s2V, s2V, n);
        PipeBarrier<PIPE_V>();
        Mul(s1V, s1V, s2V, n); // denom = sqrt(s1+eps)*sqrt(s2+eps)
        PipeBarrier<PIPE_V>();
        Div(dotV, dotV, s1V, n); // dotV = cos
        PipeBarrier<PIPE_V>();

        // posLoss = 1 - cos  -> store in s2V
        Muls(s2V, dotV, -1.0f, n);
        PipeBarrier<PIPE_V>();
        Adds(s2V, s2V, 1.0f, n);
        // negLoss = max(0, cos - margin) -> store in tmp
        Adds(tmp, dotV, -td_->margin, n);
        PipeBarrier<PIPE_V>();
        Maxs(tmp, tmp, 0.0f, n);
        PipeBarrier<PIPE_V>();

        // strict branch (legacy vcmpsel): ind_pos = max(t,0) (=1 iff t==1), ind_neg = max(-t,0)
        // (=1 iff t==-1); any other target contributes 0 -> L = ind_pos*pos + ind_neg*neg.
        Maxs(s1V, tgtf, 0.0f, n); // ind_pos = max(t, 0)
        Muls(dotV, tgtf, -1.0f, n);
        PipeBarrier<PIPE_V>();
        Maxs(dotV, dotV, 0.0f, n); // ind_neg = max(-t, 0)
        PipeBarrier<PIPE_V>();

        // L = ind_pos*posLoss + ind_neg*negLoss
        Mul(s2V, s2V, s1V, n);  // ind_pos*posLoss
        Mul(tmp, tmp, dotV, n); // ind_neg*negLoss
        PipeBarrier<PIPE_V>();
        Add(s2V, s2V, tmp, n); // L (per row) in s2V
        PipeBarrier<PIPE_V>();

        if (td_->reduction == 0) {
            // reduction "none": scale is 1, copy L -> y[rowStart:rowStart+cur]
            LocalTensor<float> outL = outQue_.AllocTensor<float>();
            DataCopy(outL, s2V, AlignUp(n, static_cast<int32_t>(kBlockBytes / sizeof(float))));
            outQue_.EnQue(outL);
            outL = outQue_.DeQue<float>();
            DataCopyExtParams cpo{1, static_cast<uint32_t>(cur * sizeof(float)), 0, 0, 0};
            DataCopyPad(yGm_[rowStart], outL, cpo);
            outQue_.FreeTensor(outL);
            return;
        }
        // sum/mean: scale by meanCoef (1 for sum, 1/N for mean), reduce the cur per-row losses
        // via an AR-pattern ReduceSum of a [cur, dA]-shaped source is not applicable here (1-D),
        // so reduce as [cur, 1]->... instead sum with a small ReduceSum over the tile row vector.
        if (td_->meanCoef != 1.0f) {
            Muls(s2V, s2V, td_->meanCoef, n);
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<float> tileSum = tileSumBuf_.Get<float>();
        LocalTensor<float> acc = accBuf_.Get<float>();
        LocalTensor<float> work = redWork_.Get<float>();
        ReduceSum<float>(tileSum, s2V, work, n);
        PipeBarrier<PIPE_V>();
        Add(acc, acc, tileSum, 1);
        PipeBarrier<PIPE_V>();
    }

    // zero the padded lanes [d, dA) of each of the `cur` rows in a [cur, dA] fp32 buffer,
    // so an AR reduce over the inner dA sums only the real D elements.
    // Duplicate needs a 32B-aligned start, so it must not start at the raw `d` (offset 4*d
    // is only 32B-aligned when d % 8 == 0, else VEC_ERROR). Start at the T-block boundary
    // instead: CopyIn's DataCopyPad rightPadding already zero-filled [d, AlignUp(d, beT)),
    // and 4*AlignUp(d, beT) is always a 32B multiple (beT is 8 for 4B T, 16 for fp16).
    __aicore__ inline void ZeroRowPad(const LocalTensor<float>& buf, int64_t cur, int64_t d, int64_t dA)
    {
        const int64_t start = AlignUp(d, static_cast<int64_t>(kBlockBytes / sizeof(T)));
        if (dA <= start) {
            return;
        }
        for (int64_t r = 0; r < cur; ++r) {
            Duplicate(buf[r * dA + start], 0.0f, static_cast<int32_t>(dA - start));
        }
    }

    __aicore__ inline void CastToF32(const LocalTensor<float>& dst, const LocalTensor<T>& src, int64_t cnt)
    {
        if constexpr (AscendC::IsSameType<T, float>::value) {
            DataCopy(dst, src, AlignUp(cnt, static_cast<int64_t>(kBlockBytes / sizeof(float))));
        } else {
            Cast(dst, src, RoundMode::CAST_NONE, static_cast<int32_t>(cnt));
        }
        PipeBarrier<PIPE_V>();
    }

    // rightPadding for the final 32B block: must be < blockElems (skill A1)
    __aicore__ inline uint8_t BlockPadElems(int64_t cnt)
    {
        const int64_t be = kBlockBytes / sizeof(T);
        const int64_t rem = cnt % be;
        return rem == 0 ? 0 : static_cast<uint8_t>(be - rem);
    }

    template <typename U>
    __aicore__ inline int64_t AlignUp(int64_t v, U a)
    {
        return (v + a - 1) / a * a;
    }

    const CosineEmbeddingLossTilingData* td_ = nullptr;
    TPipe* pipe_ = nullptr;
    int64_t blockIdx_ = 0;
    int64_t rowBase_ = 0;
    int64_t rows_ = 0;

    GlobalTensor<T> x1Gm_, x2Gm_, tgtGm_;
    GlobalTensor<float> yGm_;

    TQue<QuePosition::VECIN, kBufNum> inX1Que_, inX2Que_, inTgtQue_;
    TQue<QuePosition::VECOUT, kBufNum> outQue_;
    TBuf<TPosition::VECCALC> x1fBuf_, x2fBuf_, prodBuf_, sqBuf_, redWork_, reduceTmpBuf_;
    TBuf<TPosition::VECCALC> dotBuf_, s1Buf_, s2Buf_, tgtfBuf_, tmpBuf_;
    TBuf<TPosition::VECCALC> accBuf_, tileSumBuf_;
};

} // namespace NsCosineEmbeddingLoss

#endif // OPS_LOSS_COSINE_EMBEDDING_LOSS_H_
