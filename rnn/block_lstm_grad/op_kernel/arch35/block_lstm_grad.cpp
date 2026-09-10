/*!
 * \file block_lstm_grad.cpp
 * \brief Kernel entry for unified TF BlockLSTMGrad (V1+V2) -- fp32/fp16, ONE launch, Ascend 950PR.
 *
 *   phase 0  pad restage: x/w/peep/gates/cs_prev/h_prev/grads -> zero-padded ws copies
 *   phase A  reverse recurrence -> dG, dh/dcs carries, db accumulated in UB
 *   phase B  dX = dG @ w[0:I]^T
 *   phase C  dW += xh^T @ dG  (workspace partial + SyncAll<true> + deterministic sum)
 *
 * V1+V2 unified via gate_order attribute. Peephole gradients are computed when use_peephole=true.
 * cell_clip derivative is deliberately ignored (reproduces TF's own inconsistency).
 *
 * DETERMINISTIC REDUCTION: w_grad, b_grad, and peephole grads are written as per-cluster partials
 * to workspace. After all AIVs finish, SyncAll<true>() syncs only AIVs across clusters (AIC is
 * not involved -- it returns immediately from SyncAll<true>()). Cluster 0's AIV-0 then reads all
 * partials and sums them in a fixed order, producing a deterministic result. This replaces the
 * non-deterministic atomic-add approach.
 *
 * TF PARITY / ODD SHAPES: the op accepts ANY I and H. Phase 0 restages every REAL-extent user
 * input into a zero-padded workspace copy (padI/padH = extents rounded up to the dtype's C0),
 * byte-granular on the read side so no access crosses a tensor end; the whole compute then runs
 * in padded units; the eight GM outputs are written back at REAL extents, byte-granular on the
 * write side. The pad columns are zero and the weights' pad columns are zero, so every gate
 * gradient's pad lane is exactly zero and nothing leaks across the pad boundary.
 *
 * ⚠ SINGLE TU, TWO DTYPES, RUNTIME DISPATCH -- the layer_norm_v3 / dynamic_rnn style. TilingFunc
 * encodes the input dtype into the tiling key (1 = fp16, 0 = fp32); the entry decodes it and
 * instantiates block_lstm_grad_impl<T> exactly once per dtype. No build-system dtype macros.
 */
#include "block_lstm_grad_impl.h"

/* TEMPORARY DEBUG ABLATION (remove before delivery): 0 = all phases (production),
 * 1 = phase A only, 2 = phase B only, 3 = phase C only,
 * 4 = A protocol-only (both sides signal, no compute), 5 = A cube-compute only,
 * 6 = A vector-compute only. Localises the mBlk=32 hang. */
#ifndef BLG_DBG_PHASE
#define BLG_DBG_PHASE 0
#endif

namespace {

/* Byte-granular GM->UB read of n REAL elements (pads tails itself with zeros via the caller's
 * Duplicate). 4-arg pad form; DataCopyPadExtParams{} = no auto padding, byte units. */
template <typename T>
__aicore__ inline void PadIn(AscendC::LocalTensor<T> ub,
                             AscendC::GlobalTensor<T> gm, uint32_t n)
{
    AscendC::DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = n * sizeof(T);
    p.srcStride = 0;
    p.dstStride = 0;
    AscendC::DataCopyPad(ub, gm, p, AscendC::DataCopyPadExtParams<T>());
}

/* Byte-granular UB->GM write of n elements at a REAL-strided GM offset. */
template <typename T>
__aicore__ inline void PadOut(AscendC::GlobalTensor<T> gm,
                              const AscendC::LocalTensor<T>& ub, uint32_t n)
{
    AscendC::DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = n * sizeof(T);
    p.srcStride = 0;
    p.dstStride = 0;
    AscendC::DataCopyPad(gm, ub, p);
}

/* One [T,B,W] plane (user dtype IT) -> padded fp32 ws copy (compute dtype CT), this
 * cluster's rows [r0,r1), this subcore's t parity. A plain function, NOT a lambda:
 * bisheng's device pass does not accept lambdas here.
 * The IT row lands in itStage, is tail-zeroed to wPad, then ONE vector Cast (count
 * rounded to a 16-multiple so both operand sides stay on 32B boundaries) promotes it
 * to ctStage, and the padded fp32 row goes out with a byte-granular burst. */
template <typename IT, typename CT>
__aicore__ inline void PadTBW(__gm__ CT* ws, uint32_t off, AscendC::GlobalTensor<IT> src,
                              uint32_t wReal, uint32_t wPad, uint32_t sub, uint32_t r0,
                              uint32_t r1, uint32_t Tsteps, uint32_t B,
                              AscendC::LocalTensor<IT>& itStage, uint32_t itStageElems,
                              AscendC::LocalTensor<CT>& ctStage)
{
    AscendC::GlobalTensor<CT> dst;
    dst.SetGlobalBuffer(ws + off);
    /* ⚠ ODD rows: GM row bases (t*B+r)*wReal*esz are NOT 32B-aligned when wReal*esz%32
     * != 0 -- an aligned-chunk read + scalar slide (odda::ReadRowUnaligned). IT staging
     * layout (disjoint regions, vector-op-safe):
     *   [0, sE+16)               chunk staging
     *   [sE+16, 2*sE+32)         row destination */
    const bool oddRow = !odda::RowsAligned(wReal, sizeof(IT));
    const uint32_t tensEnd = (uint32_t)((size_t)Tsteps * B * wReal * sizeof(IT));
    const uint32_t rowDst = itStageElems + 16;
    const uint32_t castN = (wPad + 15) & ~15u;
    if (oddRow) {
        for (uint32_t t = sub; t < Tsteps; t += 2) {
            for (uint32_t r = r0; r < r1; ++r) {
                odda::ReadRowUnaligned<IT>(
                    src, (uint32_t)((size_t)(t * B + r) * wReal * sizeof(IT)),
                    wReal, tensEnd, itStage[rowDst], itStage[0]);
                if (wPad > wReal) {
                    /* scalar tail-zero (base itStage[rowDst + wReal] may be unaligned) */
                    for (uint32_t e = wReal; e < wPad; ++e) {
                        itStage.SetValue(rowDst + e, static_cast<IT>(0));
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                if constexpr (sizeof(IT) != sizeof(CT)) {
                    AscendC::Cast(ctStage, itStage[rowDst], AscendC::RoundMode::CAST_NONE,
                                  castN);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    PadOut(dst[(size_t)(t * B + r) * wPad], ctStage, wPad);
                } else {
                    PadOut(dst[(size_t)(t * B + r) * wPad], itStage[rowDst], wPad);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        return;
    }
    for (uint32_t t = sub; t < Tsteps; t += 2) {
        for (uint32_t r = r0; r < r1; ++r) {
            PadIn(itStage, src[(size_t)(t * B + r) * wReal], wReal);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (wPad > wReal) {
                AscendC::Duplicate<IT>(itStage[wReal], static_cast<IT>(0), wPad - wReal);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            if constexpr (sizeof(IT) != sizeof(CT)) {
                AscendC::Cast(ctStage, itStage, AscendC::RoundMode::CAST_NONE, castN);
                AscendC::PipeBarrier<PIPE_ALL>();
                PadOut(dst[(size_t)(t * B + r) * wPad], ctStage, wPad);
            } else {
                PadOut(dst[(size_t)(t * B + r) * wPad], itStage, wPad);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

/* Phase 0: restage this cluster's share of the REAL inputs into padded fp32 ws copies.
 *
 * Partition (no two AIVs write the same byte):
 *   - [T,B,*] tensors (x, the 7 gate planes, cs_grad, h_grad): cluster c pads rows
 *     [blockBase, blockBase+mBlk) of every t; the two subcores split the t range by parity.
 *   - [B,*] tensors (cs_prev, h_prev): same row range, t==0 only; subcore parity of r instead.
 *   - w [I+H,4H] and peep [3,H]: cluster 0 only, sub0 does w, sub1 does peep.
 * Each plane row is read with its REAL length (user dtype IT), the tail is zeroed in UB,
 * promoted to the fp32 compute dtype (CT) with ONE vector Cast, and the padded fp32 row
 * is written with a byte-granular burst -- no access ever touches bytes past the user
 * tensor, and the only rounding on the whole input side is the exact fp16->fp32
 * widening (fp16 is a strict subset of fp32: CAST_NONE loses nothing). */
template <typename IT, typename CT>
__aicore__ inline void PadGradInputs(__gm__ CT* ws, const BlockLstmGradTilingData& tdp,
                                     uint32_t cluster, uint32_t sub, uint32_t blockBase,
                                     uint32_t mBlk, uint32_t B, uint32_t I, uint32_t H,
                                     uint32_t padI, uint32_t padH, uint32_t Tsteps,
                                     AscendC::GlobalTensor<IT> xReal,
                                     AscendC::GlobalTensor<IT> wReal,
                                     AscendC::GlobalTensor<IT> wciReal,
                                     AscendC::GlobalTensor<IT> wcfReal,
                                     AscendC::GlobalTensor<IT> wcoReal,
                                     AscendC::GlobalTensor<IT> iReal,
                                     AscendC::GlobalTensor<IT> fReal,
                                     AscendC::GlobalTensor<IT> oReal,
                                     AscendC::GlobalTensor<IT> ciReal,
                                     AscendC::GlobalTensor<IT> coReal,
                                     AscendC::GlobalTensor<IT> hReal,
                                     AscendC::GlobalTensor<IT> csReal,
                                     AscendC::GlobalTensor<IT> csGradReal,
                                     AscendC::GlobalTensor<IT> hGradReal,
                                     AscendC::GlobalTensor<IT> csPrevReal,
                                     AscendC::GlobalTensor<IT> hPrevReal)
{
    const uint32_t r0 = blockBase;
    const uint32_t r1 = (blockBase + mBlk < B) ? (blockBase + mBlk) : B;
    const uint32_t wRow = blg::GATES * padH;               // padded w row length
    /* v1.5: from fp32 H=4096 up the WHOLE-ROW w restage alone is UB-sized (the IT row
     * stage + the CT cast/repack stage together track ~4x wRow bytes). The w restage
     * then moves in nsW-wide column blocks instead -- per (row, gate, block): read the
     * block's REAL columns byte-granularly, zero the pad tail, ONE cast, one aligned
     * padded-row write. Every other plane still restages row-wise (its width is padH,
     * which fits). */
    const bool wSlab = (size_t)16 * wRow + 1024 > (size_t)240 * 1024;
    const uint32_t nsW = 4096;                             // w-restage block width (16-aligned)
    uint32_t stageElems = (padI > padH) ? padI : padH;
    if (!wSlab && wRow > stageElems) { stageElems = wRow; }
    if (wSlab && nsW > stageElems) { stageElems = nsW; }
    /* Dual staging, byte-disjoint and 32B-aligned at every region base:
     *   IT block [0, itBytes):  [0, itElems) chunk | [itElems+16, ...) row dst
     *   CT block [ctBase*4, ..): cast-out region + w-repack-out region.
     * v1.5: the row-dst region only exists while some row base can be UNALIGNED (odd
     * I/H/4H -- anyOdd); with everything aligned the single [0, itElems) chunk region
     * is the whole IT block, which is what keeps the H=16K restage inside UB.
     * (IT region bases stay aligned because every region offset is a multiple of 16
     * elements and the whole IT block is rounded up to 32 bytes.) */
    const uint32_t itElems = (stageElems + 15) / 16 * 16 + 16;
    const bool oddX = !odda::RowsAligned(I, sizeof(IT));
    const bool oddH2 = !odda::RowsAligned(H, sizeof(IT));
    const bool oddW = !odda::RowsAligned(blg::GATES * H, sizeof(IT));
    const bool anyOdd = oddX || oddH2 || oddW;
    const uint32_t itStageElems = anyOdd ? (2 * itElems + 16) : itElems;
    AscendC::LocalTensor<IT> itStage(AscendC::TPosition::VECCALC, 0, itStageElems);
    /* ⚠⚠ LocalTensor(pos, offset, size): offset is BYTES, size is ELEMENTS (the
     * PassSlots note in the impl header). The CT stage starts AFTER the IT block,
     * 32B-ALIGNED IN BYTES -- the vector-op rule the fwd twin measured (an unaligned
     * Duplicate base raises "VEC UB not aligned", errcode 340). Passing an ELEMENT
     * count here lands mid-itStage AND misaligned; that bug shipped silently as an
     * AIV exception on every case. */
    const uint32_t itBytes = (itStageElems * sizeof(IT) + 31) / 32 * 32;
    const uint32_t ctBaseBytes = itBytes;
    const uint32_t ctStageElems = wSlab ? (stageElems + 64) : (2 * stageElems + 64);
    AscendC::LocalTensor<CT> ctStage(AscendC::TPosition::VECCALC, ctBaseBytes,
                                      ctStageElems);
    const uint32_t ctRepack = stageElems + 32;             // CT repack-out region base

    /* the 7 forward gate planes live in ONE padded region [7, T, B, padH], internal order
     * i, f, o, ci, co, h, cs (the order RecVector consumes them in). */
    const uint32_t gateT = (size_t)Tsteps * B * padH;
    PadTBW(ws, tdp.offPadX, xReal, I, padI, sub, r0, r1, Tsteps, B, itStage, itElems, ctStage);
    PadTBW(ws, tdp.offPadGates + 0 * gateT, iReal, H, padH, sub, r0, r1, Tsteps, B, itStage, itElems, ctStage);
    PadTBW(ws, tdp.offPadGates + 1 * gateT, fReal, H, padH, sub, r0, r1, Tsteps, B, itStage, itElems, ctStage);
    PadTBW(ws, tdp.offPadGates + 2 * gateT, oReal, H, padH, sub, r0, r1, Tsteps, B, itStage, itElems, ctStage);
    PadTBW(ws, tdp.offPadGates + 3 * gateT, ciReal, H, padH, sub, r0, r1, Tsteps, B, itStage, itElems, ctStage);
    PadTBW(ws, tdp.offPadGates + 4 * gateT, coReal, H, padH, sub, r0, r1, Tsteps, B, itStage, itElems, ctStage);
    PadTBW(ws, tdp.offPadGates + 5 * gateT, hReal, H, padH, sub, r0, r1, Tsteps, B, itStage, itElems, ctStage);
    PadTBW(ws, tdp.offPadGates + 6 * gateT, csReal, H, padH, sub, r0, r1, Tsteps, B, itStage, itElems, ctStage);
    PadTBW(ws, tdp.offPadCsG, csGradReal, H, padH, sub, r0, r1, Tsteps, B, itStage, itElems, ctStage);
    PadTBW(ws, tdp.offPadHG, hGradReal, H, padH, sub, r0, r1, Tsteps, B, itStage, itElems, ctStage);

    /* [B, H] pair, rows split by subcore parity. Odd H: chunk read + scalar slide +
     * scalar tail-zero (same oddda discipline as PadTBW). */
    {
        AscendC::GlobalTensor<CT> dstC, dstH;
        dstC.SetGlobalBuffer(ws + tdp.offPadCsP);
        dstH.SetGlobalBuffer(ws + tdp.offPadHp);
        const bool oddH = !odda::RowsAligned(H, sizeof(IT));
        const uint32_t cspTensEnd = (uint32_t)((size_t)B * H * sizeof(IT));
        /* v1.5: the second staging region only exists for the odd-row slide; aligned
         * rows stage at [0] (the chunk region) -- see the anyOdd sizing note above. */
        const uint32_t rowDstC = oddH ? (itElems + 16) : 0;
        for (uint32_t r = r0 + sub; r < r1; r += 2) {
            /* explicit pair loop, NO pointer arrays: bisheng's device pass chokes on
             * address-taken runtime-indexed locals (measured: VEC-UB-misalign fault) */
            for (uint32_t p = 0; p < 2; ++p) {
                const AscendC::GlobalTensor<IT>& srcT = (p == 0) ? csPrevReal : hPrevReal;
                AscendC::GlobalTensor<CT>& dstT = (p == 0) ? dstC : dstH;
                if (oddH) {
                    odda::ReadRowUnaligned<IT>(srcT,
                                               (uint32_t)((size_t)r * H * sizeof(IT)),
                                               H, cspTensEnd, itStage[rowDstC], itStage[0]);
                    for (uint32_t e = H; e < padH; ++e) {
                        itStage.SetValue(rowDstC + e, static_cast<IT>(0));
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    PadIn(itStage[rowDstC], srcT[(size_t)r * H], H);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    if (padH > H) {
                        AscendC::Duplicate<IT>(itStage[rowDstC + H], static_cast<IT>(0),
                                               padH - H);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }
                if constexpr (sizeof(IT) != sizeof(CT)) {
                    const uint32_t castN = (padH + 15) & ~15u;
                    AscendC::Cast(ctStage, itStage[rowDstC], AscendC::RoundMode::CAST_NONE,
                                  castN);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    PadOut(dstT[(size_t)r * padH], ctStage, padH);
                } else {
                    PadOut(dstT[(size_t)r * padH], itStage[rowDstC], padH);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }

    if (blockBase == 0) {
        if (sub == 0) {
            /* w: [I+H, 4H] (IT) -> [padI+padH, 4*padH] (CT).
             * ⚠ ROW MAPPING: real Wx row r (< I) -> padW row r; real Whh row q (= real
             * row I+q) -> padW row padI+q (the K axis carries an I->padI ROW GAP).
             * ⚠ PER-GATE REPACK when padH > H: the raw row is FLAT [g0|g1|g2|g3]; the
             * padded layout needs gate g's H columns at [g*padH, g*padH+H) with zero
             * gaps. Scalar repack (in CT) into the repack staging region, then one
             * aligned row write. (Both bugs measured on the fwd twin: flat copy made
             * gate3 read as zero and gates 1-2 read neighbouring gates' columns.)
             * ⚠ ODD rows (4H*esz(IT) % 32 != 0): chunk read + scalar slide. */
            AscendC::GlobalTensor<CT> dst;
            dst.SetGlobalBuffer(ws + tdp.offPadW);
            const uint32_t rowsReal = I + H;
            const uint32_t rowsPad = padI + padH;
            const uint32_t wTensEnd =
                (uint32_t)((size_t)rowsReal * blg::GATES * H * sizeof(IT));
            const uint32_t rowDstW = oddW ? (itElems + 16) : 0;
            if (wSlab) {
                /* v1.5 block-slabbed w restage (H >= ~4K): per (row, gate, block) the
                 * block's REAL columns come in byte-granularly (chunk+slide when the
                 * base is unaligned), the pad tail zeroes, ONE cast, one aligned
                 * padded-row write. The gap rows zero per block too -- a [wRow] zero
                 * row no longer fits either. */
                for (uint32_t row = 0; row < rowsReal; ++row) {
                    const uint32_t dstRow = (row < I) ? row : (padI + (row - I));
                    for (uint32_t g = 0; g < blg::GATES; ++g) {
                        for (uint32_t cb0 = 0; cb0 < padH; cb0 += nsW) {
                            const uint32_t nb =
                                (H > cb0) ? ((H - cb0 < nsW) ? (H - cb0) : nsW) : 0;
                            if (nb > 0) {
                                const uint32_t byteStart = (uint32_t)(
                                    ((size_t)row * blg::GATES * H + g * H + cb0) *
                                    sizeof(IT));
                                if (oddW) {
                                    odda::ReadRowUnaligned<IT>(wReal, byteStart, nb, wTensEnd,
                                                               itStage[rowDstW], itStage[0]);
                                } else {
                                    PadIn(itStage[rowDstW],
                                          wReal[(size_t)row * blg::GATES * H + g * H + cb0],
                                          nb);
                                    AscendC::PipeBarrier<PIPE_ALL>();
                                }
                                if (nsW > nb) {
                                    /* ⚠ alignment-safe tail zero: at the straddling block
                                     * nb = H mod nsW can be non-C0 -- a vector Duplicate
                                     * base rowDstW+nb is then not 32B aligned and raises
                                     * VEC-UB-not-aligned (errcode 340, measured at
                                     * odd H=4097/padH=4104, 2026-09-05). Scalar-fill the
                                     * tail whenever the base is off the vector grid. */
                                    const uint32_t alV = 32 / sizeof(IT);
                                    if (nb % alV == 0) {
                                        AscendC::Duplicate<IT>(itStage[rowDstW + nb],
                                                               static_cast<IT>(0), nsW - nb);
                                    } else {
                                        for (uint32_t e = 0; e < nsW - nb; ++e) {
                                            itStage.SetValue(rowDstW + nb + e,
                                                             static_cast<IT>(0));
                                        }
                                    }
                                    AscendC::PipeBarrier<PIPE_ALL>();
                                }
                            } else {
                                AscendC::Duplicate<IT>(itStage[rowDstW], static_cast<IT>(0),
                                                       nsW);
                                AscendC::PipeBarrier<PIPE_ALL>();
                            }
                            if constexpr (sizeof(IT) != sizeof(CT)) {
                                AscendC::Cast(ctStage, itStage[rowDstW],
                                              AscendC::RoundMode::CAST_NONE, nsW);
                                AscendC::PipeBarrier<PIPE_ALL>();
                                /* ⚠ 2026-09-07: clamp the write to the segment tail --
                                 * the last cb0 block carries nb real columns plus the
                                 * pad tail, and a full-nsW write runs 4088 columns past
                                 * the gate segment (and, on the LAST row, 4088 elements
                                 * past the whole offPadW plane into whatever plane
                                 * follows -- measured: the peep plane got zeroed and
                                 * every peephole case's cs_prev_grad blew up). */
                                const uint32_t wW = (padH - cb0 < nsW) ? (padH - cb0) : nsW;
                                PadOut(dst[(size_t)dstRow * wRow + g * padH + cb0], ctStage,
                                       wW);
                            } else {
                                const uint32_t wW = (padH - cb0 < nsW) ? (padH - cb0) : nsW;
                                PadOut(dst[(size_t)dstRow * wRow + g * padH + cb0],
                                       itStage[rowDstW], wW);
                            }
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                    }
                }
                if (padI > I || padH > H) {
                    AscendC::Duplicate<CT>(ctStage, static_cast<CT>(0), nsW);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    for (uint32_t row = I; row < padI; ++row) {
                        for (uint32_t g = 0; g < blg::GATES; ++g) {
                            for (uint32_t cb0 = 0; cb0 < padH; cb0 += nsW) {
                                const uint32_t wW = (padH - cb0 < nsW) ? (padH - cb0) : nsW;
                                PadOut(dst[(size_t)row * wRow + g * padH + cb0], ctStage, wW);
                                AscendC::PipeBarrier<PIPE_ALL>();
                            }
                        }
                    }
                    for (uint32_t row = padI + H; row < rowsPad; ++row) {
                        for (uint32_t g = 0; g < blg::GATES; ++g) {
                            for (uint32_t cb0 = 0; cb0 < padH; cb0 += nsW) {
                                const uint32_t wW = (padH - cb0 < nsW) ? (padH - cb0) : nsW;
                                PadOut(dst[(size_t)row * wRow + g * padH + cb0], ctStage, wW);
                                AscendC::PipeBarrier<PIPE_ALL>();
                            }
                        }
                    }
                }
            }
            /* peephole weights: [3, H] (IT) -> [3, padH] (CT).
             * ⚠ 2026-09-07: this block used to be the ELSE of `if (wSlab)` -- i.e. it
             * only ran when the w restage was ROW-WISE. Every H >= ~4K shape takes the
             * wSlab branch and SKIPPED the peephole pad entirely, leaving wciGM/wcfGM/
             * wcoGM zero (measured: B=513/H=4104 peep case lost the whole cs_prev_grad
             * peephole feed-through, wci^2 probe read back 0). It is unconditional
             * now (both w-restage paths fall through to it): the [3, padH] region is
             * independent of how w was restaged. */
            {
                const AscendC::GlobalTensor<IT>* srcPeep[3] = {&wciReal, &wcfReal, &wcoReal};
                AscendC::GlobalTensor<CT> dst;
                dst.SetGlobalBuffer(ws + tdp.offPadPeep);
                for (uint32_t p = 0; p < 3; ++p) {
                    PadIn(itStage, *srcPeep[p], H);            // base aligned, odd length is legal
                    AscendC::PipeBarrier<PIPE_ALL>();
                    if (padH > H) {
                        /* scalar tail-zero: Duplicate base itStage[H] may be unaligned */
                        for (uint32_t e = H; e < padH; ++e) {
                            itStage.SetValue(e, static_cast<IT>(0));
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    if constexpr (sizeof(IT) != sizeof(CT)) {
                        const uint32_t castN = (padH + 15) & ~15u;
                        AscendC::Cast(ctStage, itStage, AscendC::RoundMode::CAST_NONE, castN);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        PadOut(dst[p * padH], ctStage, padH);
                    } else {
                        PadOut(dst[p * padH], itStage, padH);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            /* ⚠ 2026-09-07: this ROW-WISE restage must ONLY run when !wSlab. The wSlab
             * branch above used to end in `return;`; the 2026-09-07 peephole fix made
             * the peep pad unconditional by replacing that return with a fall-through
             * -- which also re-enabled THIS loop for slab shapes. Its [wRow]-wide
             * ctStage repack staging only exists in the !wSlab UB budget (wSlab sizes
             * ctStage to nsW+64), so on every H >= ~4K shape the SetValue cascade ran
             * off the staging and the PadOut wrote garbage into every W gate segment
             * except the first (measured: dX/dh_prev f/g/o segments wrong at
             * B=513/H=4097; segment 0 fell inside the legal staging and stayed
             * correct, which is why dW/db/dcs_prev -- none of which read W's later
             * gate segments -- were never affected). */
            if (!wSlab) {
            const uint32_t wCastN = (blg::GATES * H + 15) & ~15u;
            for (uint32_t row = 0; row < rowsReal; ++row) {
                const uint32_t dstRow = (row < I) ? row : (padI + (row - I));
                if (oddW) {
                    odda::ReadRowUnaligned<IT>(
                        wReal, (uint32_t)((size_t)row * blg::GATES * H * sizeof(IT)),
                        blg::GATES * H, wTensEnd, itStage[rowDstW], itStage[0]);
                } else {
                    PadIn(itStage[rowDstW], wReal[(size_t)row * blg::GATES * H],
                          blg::GATES * H);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                /* promote the flat IT row to CT once (fp32 path: the same bytes, no
                 * cast) -- then per-gate repack in CT when padding inserts gaps. */
                if constexpr (sizeof(IT) != sizeof(CT)) {
                    AscendC::Cast(ctStage, itStage[rowDstW], AscendC::RoundMode::CAST_NONE,
                                  wCastN);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    if (padH > H) {
                        for (uint32_t g = 0; g < blg::GATES; ++g) {
                            for (uint32_t j = 0; j < H; ++j) {
                                ctStage.SetValue(ctRepack + g * padH + j,
                                                 ctStage.GetValue(g * H + j));
                            }
                            for (uint32_t j = H; j < padH; ++j) {
                                ctStage.SetValue(ctRepack + g * padH + j, static_cast<CT>(0));
                            }
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                        PadOut(dst[(size_t)dstRow * wRow], ctStage[ctRepack], wRow);
                    } else {
                        PadOut(dst[(size_t)dstRow * wRow], ctStage, wRow);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    if (padH > H) {
                        for (uint32_t g = 0; g < blg::GATES; ++g) {
                            for (uint32_t j = 0; j < H; ++j) {
                                ctStage.SetValue(ctRepack + g * padH + j,
                                                 itStage[rowDstW].GetValue(g * H + j));
                            }
                            for (uint32_t j = H; j < padH; ++j) {
                                ctStage.SetValue(ctRepack + g * padH + j, static_cast<CT>(0));
                            }
                        }
                        AscendC::PipeBarrier<PIPE_ALL>();
                        PadOut(dst[(size_t)dstRow * wRow], ctStage[ctRepack], wRow);
                    } else {
                        PadOut(dst[(size_t)dstRow * wRow], itStage[rowDstW], wRow);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            /* zero-fill BOTH gaps: rows [I, padI) and [padI+H, padI+padH) */
            AscendC::Duplicate<CT>(ctStage, static_cast<CT>(0), wRow);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t row = I; row < padI; ++row) {
                PadOut(dst[(size_t)row * wRow], ctStage, wRow);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            for (uint32_t row = padI + H; row < rowsPad; ++row) {
                PadOut(dst[(size_t)row * wRow], ctStage, wRow);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            }
        }
    }
}

/* The whole operator body: CT is the COMPUTE dtype (always fp32 now -- see the tiling
 * note), IT is the user-facing I/O dtype (half or float). Phase 0 upcasts every real
 * input into padded fp32 ws copies, the three compute phases run in CT, and each of
 * the eight outputs rounds ONCE on its way out (scatter Cast / reduce Cast) -- the
 * same computation graph as TF's fp32-internal reference. */
template <typename CT, typename IT>
__aicore__ inline void block_lstm_grad_impl(
    const BlockLstmGradTilingData& tdp,
    GM_ADDR seq_len_max, GM_ADDR x, GM_ADDR cs_prev, GM_ADDR h_prev, GM_ADDR w, GM_ADDR wci,
    GM_ADDR wcf, GM_ADDR wco, GM_ADDR b, GM_ADDR in_i, GM_ADDR in_cs, GM_ADDR in_f, GM_ADDR in_o,
    GM_ADDR in_ci, GM_ADDR in_co, GM_ADDR in_h, GM_ADDR cs_grad, GM_ADDR h_grad, GM_ADDR x_grad,
    GM_ADDR cs_prev_grad, GM_ADDR h_prev_grad, GM_ADDR w_grad, GM_ADDR wci_grad, GM_ADDR wcf_grad,
    GM_ADDR wco_grad, GM_ADDR b_grad, GM_ADDR workspace)
{
    (void)b;
    /* seq_len_max is authoritative ON DEVICE (see below); tdp is const, so the
     * override lives in a local that the Layout build reads. */
    uint32_t seqLenMaxOv = tdp.seqLenMax;
    bool haveOv = false;

    /* seq_len_max is authoritative ON DEVICE. The tiling side only sees the tensor's VALUE when
     * the framework feeds it real data (GEIR); under a raw kernel launch tiling gets shape dicts
     * only and silently falls back to T, which computes T reverse-recurrence steps instead of
     * seq_len_max -- an exponential-amplitude error, not a rounding one. Read the scalar here and
     * clamp to [0, T). Both the AIC and every AIV execute this load; it is read-only, and every
     * later use of the sequence length goes through Layout::seqMax, so one override covers all
     * three phases. */
    {
        const int64_t slm = *(reinterpret_cast<__gm__ int64_t*>(seq_len_max));
        if (slm >= 0 && slm < static_cast<int64_t>(tdp.timeStep)) {
            seqLenMaxOv = static_cast<uint32_t>(slm);
            haveOv = true;
        }
    }

    const uint32_t I = tdp.inputSize, H = tdp.hiddenSize, B = tdp.batch;
    const uint32_t padI = tdp.padI, padH = tdp.padH;

    const uint32_t seqLenEff = haveOv ? seqLenMaxOv : tdp.seqLenMax;
    /* v1.2: the phase Layout runs on the UB-feasible CHUNK (rowChunkB); a cluster owns
     * rowsPerBlock = rowChunkB * rowChunks rows and the phases below iterate the chunks.
     * When tiledB == 0 the chunk IS the cluster (rowChunks == 1) -- the v1.0 path. */
    const uint32_t mChunk = tdp.tiledB ? tdp.rowChunkB : tdp.rowsPerBlock;
    const uint32_t mClus = tdp.rowsPerBlock;
    const uint32_t rowChunks = (mClus % mChunk == 0) ? (mClus / mChunk) : 1;
    const blg::Layout L(B, padI, padH, tdp.timeStep, seqLenEff,
                        mChunk, tdp.tChunkX, tdp.iChunk, tdp.tChunkW, tdp.jChunk, mClus, rowChunks,
                        tdp.kTileB);

    uint32_t cluster;
    if ASCEND_IS_AIV {
        cluster = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
    } else {
        cluster = AscendC::GetBlockIdx();
    }
    /* cluster owns rows [cluster*mClus, cluster*mClus + mClus); blockBase is the
     * cluster's FIRST row. The phases loop over `rowChunks` internal chunks. */
    const uint32_t blockBase = cluster * mClus;
    if (blockBase >= L.b) {
        return;
    }

    __gm__ CT* ws = (__gm__ CT*)workspace;

    /* WS staging planes the compute phases and the final scatter read/write: CT. */
    AscendC::GlobalTensor<CT> xGM, csPrevGM, hPrevGM, wGM, fiGM, fcsGM, ffGM, foGM, fciGM, fcoGM,
        fhGM, csGradGM, hGradGM, dgGM, xhTGM, oXGM, oCspGM, oHpGM;
    AscendC::GlobalTensor<CT> wciGM, wcfGM, wcoGM;
    AscendC::GlobalTensor<CT> wParGM, bParGM;
    AscendC::GlobalTensor<float> oWciGF, oWcfGF, oWcoGF;   /* peep partials: FP32 in WS */
    /* USER output tensors: IT (rounded once at the boundary). */
    AscendC::GlobalTensor<IT> oWGM, oBGM, oWciG, oWcfG, oWcoG;

    /* REAL user tensors -- read ONLY by phase 0 (PadGradInputs), never by a compute phase. */
    AscendC::GlobalTensor<IT> xReal, csPrevReal, hPrevReal, wReal, wciReal, wcfReal, wcoReal;
    AscendC::GlobalTensor<IT> iReal, fReal, oReal, ciReal, coReal, hReal, csReal;
    AscendC::GlobalTensor<IT> csGradReal, hGradReal;
    xReal.SetGlobalBuffer((__gm__ IT*)x);
    csPrevReal.SetGlobalBuffer((__gm__ IT*)cs_prev);
    hPrevReal.SetGlobalBuffer((__gm__ IT*)h_prev);
    wReal.SetGlobalBuffer((__gm__ IT*)w);
    wciReal.SetGlobalBuffer((__gm__ IT*)wci);
    wcfReal.SetGlobalBuffer((__gm__ IT*)wcf);
    wcoReal.SetGlobalBuffer((__gm__ IT*)wco);
    iReal.SetGlobalBuffer((__gm__ IT*)in_i);
    fReal.SetGlobalBuffer((__gm__ IT*)in_f);
    oReal.SetGlobalBuffer((__gm__ IT*)in_o);
    ciReal.SetGlobalBuffer((__gm__ IT*)in_ci);
    coReal.SetGlobalBuffer((__gm__ IT*)in_co);
    hReal.SetGlobalBuffer((__gm__ IT*)in_h);
    csReal.SetGlobalBuffer((__gm__ IT*)in_cs);
    csGradReal.SetGlobalBuffer((__gm__ IT*)cs_grad);
    hGradReal.SetGlobalBuffer((__gm__ IT*)h_grad);

    /* PADDED workspace copies -- what every compute phase actually reads. */
    {
        const uint32_t gateT = (size_t)tdp.timeStep * B * padH;
        dgGM.SetGlobalBuffer(ws + tdp.offDg);
        xhTGM.SetGlobalBuffer(ws + tdp.offXhT + (size_t)cluster * (padI + padH) * L.kTot);
        xGM.SetGlobalBuffer(ws + tdp.offPadX);
        fiGM.SetGlobalBuffer(ws + tdp.offPadGates + 0 * gateT);          // i
        ffGM.SetGlobalBuffer(ws + tdp.offPadGates + 1 * gateT);          // f
        foGM.SetGlobalBuffer(ws + tdp.offPadGates + 2 * gateT);          // o
        fciGM.SetGlobalBuffer(ws + tdp.offPadGates + 3 * gateT);         // ci
        fcoGM.SetGlobalBuffer(ws + tdp.offPadGates + 4 * gateT);         // co
        fhGM.SetGlobalBuffer(ws + tdp.offPadGates + 5 * gateT);          // h
        fcsGM.SetGlobalBuffer(ws + tdp.offPadGates + 6 * gateT);         // cs
        csGradGM.SetGlobalBuffer(ws + tdp.offPadCsG);
        hGradGM.SetGlobalBuffer(ws + tdp.offPadHG);
        csPrevGM.SetGlobalBuffer(ws + tdp.offPadCsP);
        hPrevGM.SetGlobalBuffer(ws + tdp.offPadHp);
        wGM.SetGlobalBuffer(ws + tdp.offPadW);
        wciGM.SetGlobalBuffer(ws + tdp.offPadPeep);
        wcfGM.SetGlobalBuffer(ws + tdp.offPadPeep + padH);
        wcoGM.SetGlobalBuffer(ws + tdp.offPadPeep + 2 * padH);
    }

    /* OUTPUT staging: x_grad / cs_prev_grad / h_prev_grad / w_grad land in PADDED,
     * aligned WS planes (per-row GM writes are illegal for odd I/H); the final segment
     * scatter moves them to the REAL tensors (CT -> IT once). b_grad / peep grads stay
     * direct (single contiguous writes from aligned bases). */
    oXGM.SetGlobalBuffer(ws + tdp.offXG);
    oCspGM.SetGlobalBuffer(ws + tdp.offCspG);
    oHpGM.SetGlobalBuffer(ws + tdp.offHpG);
    oWGM.SetGlobalBuffer((__gm__ IT*)w_grad);
    oBGM.SetGlobalBuffer((__gm__ IT*)b_grad);
    oWciG.SetGlobalBuffer((__gm__ IT*)wci_grad);
    oWcfG.SetGlobalBuffer((__gm__ IT*)wcf_grad);
    oWcoG.SetGlobalBuffer((__gm__ IT*)wco_grad);

    wParGM.SetGlobalBuffer(ws + tdp.offWPar + (size_t)cluster * (padI + padH) * L.n4);
    /* The partial planes are CT (= fp32) for every dtype now; the float view is the
     * same bytes. Cluster stride likewise. */
    AscendC::GlobalTensor<float> wParFGM;
    {
        __gm__ float* wsF = (__gm__ float*)ws;
        wParFGM.SetGlobalBuffer(wsF + (tdp.offWPar * sizeof(CT)) / 4 +
                                (size_t)cluster * (padI + padH) * blg::GATES * padH);
    }

    AscendC::LocalTensor<float> cUB(AscendC::TPosition::VECOUT, L.recCub,
                                    L.rowsMax * (L.recSlab ? L.recHS * 2 : L.hid) *
                                        (L.recSlab ? 1 : L.recSplit));

    if ASCEND_IS_AIV {
        /* Phase 0: padded restage. padW/padPeep are written by cluster 0 but read by every
         * cluster's cube, so the write must be globally visible before any cube starts --
         * producer flush + grid barrier (the same pair phase C's reduction relies on), then
         * the per-cluster round that gates the cube's first w read. blockDim is B/mBlk
         * exactly, so every launched AIV arrives at the barrier. */
        const uint32_t sub = AscendC::GetSubBlockIdx();
        PadGradInputs(ws, tdp, cluster, sub, blockBase, mClus, B, I, H, padI, padH, tdp.timeStep,
                      xReal, wReal, wciReal, wcfReal, wcoReal, iReal, fReal, oReal, ciReal,
                      coReal, hReal, csReal, csGradReal, hGradReal, csPrevReal, hPrevReal);
        {
            AscendC::GlobalTensor<CT> padXGM;
            padXGM.SetGlobalBuffer(ws + tdp.offPadX);
            AscendC::DataCacheCleanAndInvalid<CT, AscendC::CacheLine::ENTIRE_DATA_CACHE>(padXGM);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        /* Producer round pairing the cube's post-pad wait below: V2C is a barrier that needs
         * BOTH subcores, so every AIV rides it. One extra round on each side, before the
         * phases' own per-step rounds -- counts stay paired. */
        sh::VecSignalCube();
        sh::VecWaitCube();
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if ASCEND_IS_AIC {
        sh::CubeWaitVec();
        sh::CubeSignalVec();
#ifndef BLG_ONLY_C
        for (uint32_t ck = 0; ck < rowChunks; ++ck) {
            const uint32_t ckBase = cluster * mClus + ck * mChunk;
            const uint32_t dbg = tdp.dbgPhase;
            if (dbg == 0 || dbg == 1 || dbg >= 4) {
                blg::RecCube(wGM, dgGM, cUB, ckBase, L, tdp.gateOrder);
            }
            if (dbg == 0 || dbg == 2 || dbg == 7) {
                blg::DxCube(wGM, dgGM, ckBase, L, tdp.gateOrder);
            }
        }
        /* dW is ROW-INDEPENDENT (w_grad sums every row's contribution), so it runs ONCE
         * per cluster over the cluster's FULL (t, row) K extent -- never inside the row
         * chunk loop. The per-chunk form (v1.2) shrank every Mmad's K to tcW*mBlk, which
         * below the fractal width left unmasked K-tail lanes in L0A/L0B and corrupted
         * w_grad (measured 2026-09-05); the Layout now sizes kW = tcW*mClus so this call
         * covers all rows of the cluster in fractal-safe K segments. BuildXhT (inside
         * the chunk loop above, AIV side) stages each chunk's rows into the same xhT
         * columns this reads -- the first CubeWaitVec below pairs with DwVector's first
         * VecSignalCube, which the AIV issues only after the LAST chunk's BuildXhT. */
        {
            const uint32_t dbg = tdp.dbgPhase;
            if (dbg == 0 || dbg == 3 || dbg == 8) {
                blg::DwCube(xhTGM, dgGM, blockBase, L);
            }
        }
#endif
    }
    if ASCEND_IS_AIV {
        const uint32_t sub = AscendC::GetSubBlockIdx();
        bParGM.SetGlobalBuffer(ws + tdp.offBPar + (size_t)(cluster * 2 + sub) * L.n4);
        /* b_grad accumulates in fp32 inside phase A (see RecVector); this view is the same
         * bytes for both dtypes -- the Layout reserves TakeT<float>(n4) there.
         * v1.5 slab mode: the [GATES*H] UB accumulator no longer exists (the db region
         * is [GATES*recHS]) -- RecVector flushes per (chunk, slab) straight into this
         * worker's WS partial, so the partial is zeroed HERE and the post-sweep copy
         * below is skipped. */
        AscendC::LocalTensor<float> dbAccF(AscendC::TPosition::VECCALC, L.db, L.n4);
        AscendC::LocalTensor<CT> zbuf(AscendC::TPosition::VECCALC, L.zbuf, L.in);
        if (!L.recSlab) {
            AscendC::Duplicate<float>(dbAccF, 0.0f, L.n4);
        } else {
            AscendC::LocalTensor<float> zeroF(AscendC::TPosition::VECCALC, L.zbuf, L.hid);
            /* v1.5.1: bPar rows are (s, chunk, worker)-disjoint (s-major, then chunk);
             * zero THIS worker's row in every (s, ck) block -- the flush writes each row
             * exactly once per (chunk, s, slab) pass and the reduce sums the whole
             * [workers * steps * rowChunks] row set. The chunk dimension is load-bearing:
             * a row-chunked shape (mBlkFull prime -> mBlk=1, rowChunks=683 on B=2049)
             * flushes once PER CHUNK and the (s, worker)-only layout made every chunk
             * OVERWRITE the same row, keeping just the last one (measured: f_141 db lost
             * 682/683 of its contributions, 2026-09-08). */
            const uint32_t workers = tdp.blockDim * 2;
            const uint32_t rowStr = workers * L.rowChunks;
            for (uint32_t sz = 0; sz < L.steps; ++sz) {
                for (uint32_t ck = 0; ck < L.rowChunks; ++ck) {
                    for (uint32_t g = 0; g < blg::GATES; ++g) {
                        AscendC::Duplicate<float>(zeroF, 0.0f, L.hid);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataCopy(
                            bParGM[(size_t)sz * rowStr * L.n4 + (size_t)ck * workers * L.n4 +
                                   g * L.hid],
                            zeroF, L.hid);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                }
            }
        }
        AscendC::Duplicate<CT>(zbuf, static_cast<CT>(0), L.in);
        AscendC::PipeBarrier<PIPE_ALL>();

        if (tdp.usePeephole) {
            /* Peep partials are FP32 in WS (both dtypes): region base in the fp32 view is
             * offPeepPar*sizeof(CT)/4 float elements; one packed [3H] row per
             * (s, worker) -- v1.5.1 s-major disjoint rows, same discipline as bPar. */
            const uint32_t workers = tdp.blockDim * 2;
            const size_t peepOff = (size_t)(cluster * 2 + sub) * 3 * L.hid;
            __gm__ float* wsF = (__gm__ float*)ws;
            const size_t peepBase = (tdp.offPeepPar * sizeof(CT)) / 4 + peepOff;
            oWciGF.SetGlobalBuffer(wsF + peepBase);
            oWcfGF.SetGlobalBuffer(wsF + peepBase + L.hid);
            oWcoGF.SetGlobalBuffer(wsF + peepBase + 2 * L.hid);
            /* v1.5: staged over the zbuf region (the full [hid] width) -- the t3 plane
             * is only [rowsMax, recHS] in slab mode and the zero row would run past it.
             * zbuf holds nothing live here (the x_grad tail zeros are written later). */
            AscendC::LocalTensor<float> zeroF(AscendC::TPosition::VECCALC, L.zbuf, L.hid);
            AscendC::Duplicate<float>(zeroF, 0.0f, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(oWciGF, zeroF, L.hid);
            AscendC::DataCopy(oWcfGF, zeroF, L.hid);
            AscendC::DataCopy(oWcoGF, zeroF, L.hid);
            for (uint32_t sz = 1; sz < L.steps; ++sz) {
                AscendC::DataCopy(oWciGF[(size_t)sz * workers * 3 * L.hid], zeroF, L.hid);
                AscendC::DataCopy(oWcfGF[(size_t)sz * workers * 3 * L.hid], zeroF, L.hid);
                AscendC::DataCopy(oWcoGF[(size_t)sz * workers * 3 * L.hid], zeroF, L.hid);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }

#ifndef BLG_ONLY_C
        for (uint32_t ck = 0; ck < rowChunks; ++ck) {
            const uint32_t ckBase = cluster * mClus + ck * mChunk;
            const uint32_t dbg = tdp.dbgPhase;
            if (dbg == 0 || dbg == 1 || dbg >= 4) {
            blg::RecVector(cUB, ch::DrainStripe(L.mBlk, blg::SPLIT, sub), ckBase, fiGM, fcsGM,
                           ffGM, foGM, fciGM, fcoGM, csPrevGM, csGradGM, hGradGM, dgGM, oCspGM,
                           oHpGM, L, wciGM, wcfGM, wcoGM, bParGM, oWciGF, oWcfGF, oWcoGF,
                           tdp.usePeephole, tdp.gateOrder, H, ck > 0, tdp.blockDim * 2, ck);
            }


            if (L.seqMax == 0) {
                /* Degenerate: the recurrence never ran, so the cspg/hpg staging planes
                 * were never written -- zero them for the scatter. */
                const ch::RowStripe st = ch::DrainStripe(L.mBlk, blg::SPLIT, sub);
                AscendC::Duplicate<CT>(zbuf, static_cast<CT>(0), L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t r = 0; r < st.count; ++r) {
                    PadOut(oCspGM[(size_t)(ckBase + st.base + r) * L.hid], zbuf, L.hid);
                    PadOut(oHpGM[(size_t)(ckBase + st.base + r) * L.hid], zbuf, L.hid);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            if (L.seqMax < L.steps) {
                /* x_grad rows beyond seq_len_max are zero (TF semantics) -- zero the PADDED
                 * WS rows this stripe owns (the scatter reads only real columns). */
                const ch::RowStripe st = ch::DrainStripe(L.mBlk, blg::SPLIT, sub);
                AscendC::Duplicate<CT>(zbuf, static_cast<CT>(0), L.in);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t t = L.seqMax; t < L.steps; ++t) {
                    for (uint32_t r = 0; r < st.count; ++r) {
                        PadOut(oXGM[(size_t)((t * L.mAll + ckBase + st.base + r) * L.in)],
                               zbuf, L.in);
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            if (dbg == 0 || dbg == 2 || dbg == 7) {
            blg::DxVector(oXGM, ckBase, sub, L, I, dgGM, wGM, tdp.gateOrder);
            }
            /* xh^T staging stays per-chunk (each chunk writes its own row span of the
             * cluster's xhT); dW itself moved OUT of the loop -- see the AIC side. */
            if (dbg == 0 || dbg == 3 || dbg == 8) {
            blg::BuildXhT(xGM, hPrevGM, fhGM, xhTGM, ch::DrainStripe(L.mBlk, blg::SPLIT, sub),
                          ckBase, L);
            }
        }
        {
            const uint32_t dbg = tdp.dbgPhase;
            if (dbg == 0 || dbg == 3 || dbg == 8) {
                blg::DwVector(wParGM, wParFGM, sub, L, tdp.gateOrder, false);
            }
        }
#else
        blg::BuildXhT(xGM, hPrevGM, fhGM, xhTGM, ch::DrainStripe(L.mBlk, blg::SPLIT, sub),
                      blockBase, L);
        blg::DwVector(wParGM, wParFGM, sub, L, tdp.gateOrder);
#endif

        AscendC::PipeBarrier<PIPE_ALL>();
        /* b_grad partials are FP32 in WS for every dtype now (CT == fp32): the fp32
         * accumulator goes out UNROUNDED; the single rounding happens once, in
         * ReduceBGrad's scalar cast into the IT staging row.
         * v1.5 slab mode: RecVector already flushed per (chunk, slab) into bPar (the
         * [n4] UB accumulator does not exist) -- nothing to copy. */
        if (!L.recSlab) {
            AscendC::DataCopy(bParGM, dbAccF, L.n4);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        AscendC::DataCacheCleanAndInvalid<CT, AscendC::CacheLine::ENTIRE_DATA_CACHE>(dgGM);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::SyncAll<true>();

        if (cluster == 0 && sub == 0) {
            AscendC::GlobalTensor<CT> wsGM;
            wsGM.SetGlobalBuffer(ws);
            AscendC::GlobalTensor<CT> wRedGM;
            wRedGM.SetGlobalBuffer(ws + tdp.offWRed);
            blg::ReduceWGrad(wRedGM, wsGM, wParFGM, tdp, L);
            {
                __gm__ float* wsF = (__gm__ float*)ws;
                AscendC::GlobalTensor<float> bParFGM;
                bParFGM.SetGlobalBuffer(wsF + (tdp.offBPar * sizeof(CT)) / 4);
                blg::ReduceBGrad<CT, IT>(oBGM, bParFGM, tdp, L);
            }
            if (tdp.usePeephole) {
                __gm__ float* wsF = (__gm__ float*)ws;
                AscendC::GlobalTensor<float> peepFGM;
                peepFGM.SetGlobalBuffer(wsF + (tdp.offPeepPar * sizeof(CT)) / 4);
                blg::ReducePeepGrad<CT, IT>((__gm__ IT*)wci_grad, (__gm__ IT*)wcf_grad,
                                            (__gm__ IT*)wco_grad, peepFGM, tdp, L);
            } else {
                /* No peephole: the three peep outputs are exactly zero. The zero row is
                 * IT-typed (byte-reinterpreted off the L.db float region); Duplicate
                 * count rounded to 16 so the half lane stays on 32B boundaries. */
                AscendC::LocalTensor<CT> zeroF(AscendC::TPosition::VECCALC, L.db, L.hid);
                AscendC::LocalTensor<IT> zero = zeroF.template ReinterpretCast<IT>();
                const uint32_t zeroN = (L.hid + 15) & ~15u;
                AscendC::Duplicate<IT>(zero, static_cast<IT>(0), zeroN);
                AscendC::PipeBarrier<PIPE_ALL>();
                PadOut(oWciG, zero, H);
                PadOut(oWcfG, zero, H);
                PadOut(oWcoG, zero, H);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }

        /* ⚠ GRID BARRIER then GLOBAL SEGMENT SCATTER: the scatter reads WS rows OTHER
         * clusters wrote (x/csp/hp) and the REDUCED w_grad (cluster 0 just landed it),
         * so everything must be visible cluster-wide first. Ownership of the real
         * tensors' 32B segments is global and disjoint (segment k -> worker k%workers);
         * aligned shapes take the direct striped-row copy inside ScatterTensor. */
        AscendC::SyncAll<true>();
        {
            const uint32_t workerId = cluster * 2 + sub;
            const uint32_t workers = tdp.blockDim * 2;
            /* v1.5: in slab mode the [n4]-wide scatter staging cannot exist (a [4H]
             * row is UB-sized at 16K hidden); the scatter rows then move in
             * [max(I,H)]-wide segments through the zbuf region (full width by
             * construction, and idle here). */
            const uint32_t sbufElems = L.recSlab ? blg::Max2(L.in, L.hid) : L.n4;
            const uint32_t sbufOff = L.recSlab ? L.zbuf : L.t3;
            AscendC::LocalTensor<CT> sbuf(AscendC::TPosition::VECCALC, sbufOff, sbufElems);
            AscendC::GlobalTensor<IT> xgGM, cspgGM, hpgGM;
            AscendC::GlobalTensor<CT> wRedGM;
            xgGM.SetGlobalBuffer((__gm__ IT*)x_grad);
            cspgGM.SetGlobalBuffer((__gm__ IT*)cs_prev_grad);
            hpgGM.SetGlobalBuffer((__gm__ IT*)h_prev_grad);
            wRedGM.SetGlobalBuffer(ws + tdp.offWRed);
            odda::ScatterTensor<CT, IT>(xgGM, oXGM, (size_t)tdp.timeStep * B, I, L.in,
                                        0, 0, workerId, workers, sbuf, sbufElems);
            odda::ScatterTensor<CT, IT>(cspgGM, oCspGM, B, H, L.hid, 0, 0, workerId, workers,
                                        sbuf, sbufElems);
            odda::ScatterTensor<CT, IT>(hpgGM, oHpGM, B, H, L.hid, 0, 0, workerId, workers,
                                        sbuf, sbufElems);
            odda::ScatterTensor<CT, IT>(oWGM, wRedGM, I + H, blg::GATES * H,
                                        blg::GATES * H, I, padI - I, workerId, workers, sbuf,
                                        sbufElems);
            if (L.recSlab) {
                /* b_grad: the per-worker WS partials are [GATES, padH] planes -- gate g's
                 * real columns sit at [g*padH, g*padH+H), NOT at packed g*H. A single flat
                 * scatter (wReal=4H, wPad=n4) reads the inter-gate pad columns as data and
                 * shifts every gate segment by g*(padH-H) (measured: db f/g/o shifted -7/
                 * -14/-21 at H=4097, 2026-09-07). Scatter PER GATE SEGMENT instead: each
                 * leg is a proper padded-row scatter (wReal=H, wPad=padH) whose source
                 * base is g*padH and whose destination base is gCol[g]*H (gate_order). */
                __gm__ float* wsF = (__gm__ float*)ws;
                AscendC::GlobalTensor<float> bRedFGM;
                bRedFGM.SetGlobalBuffer(wsF + (tdp.offBPar * sizeof(CT)) / 4);
                uint32_t dbCol[4] = {0, 1, 2, 3};
                if (tdp.gateOrder == 1) { dbCol[0] = 0; dbCol[1] = 2; dbCol[2] = 1; dbCol[3] = 3; }
                for (uint32_t g = 0; g < blg::GATES; ++g) {
                    odda::ScatterTensor<CT, IT>(oBGM[dbCol[g] * H],
                                                bRedFGM[g * L.hid], 1, H, L.hid, 0, 0,
                                                workerId, workers, sbuf, sbufElems);
                }
            }

        }

    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

}   // namespace



extern "C" __global__ __aicore__ void block_lstm_grad(
    GM_ADDR seq_len_max, GM_ADDR x, GM_ADDR cs_prev, GM_ADDR h_prev, GM_ADDR w, GM_ADDR wci,
    GM_ADDR wcf, GM_ADDR wco, GM_ADDR b, GM_ADDR in_i, GM_ADDR in_cs, GM_ADDR in_f, GM_ADDR in_o,
    GM_ADDR in_ci, GM_ADDR in_co, GM_ADDR in_h, GM_ADDR cs_grad, GM_ADDR h_grad, GM_ADDR x_grad,
    GM_ADDR cs_prev_grad, GM_ADDR h_prev_grad, GM_ADDR w_grad, GM_ADDR wci_grad, GM_ADDR wcf_grad,
    GM_ADDR wco_grad, GM_ADDR b_grad, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(BlockLstmGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(BlockLstmGradTilingData, tdp, tiling);
    AscendC::InitSocState();

    /* The dtype rides in TilingData::isFp16 (NOT the tiling key -- see the measured
     * note in block_lstm_tiling.cpp). This dispatch is the ONLY dtype decision point. */
    if (tdp.isFp16 != 0) {
        block_lstm_grad_impl<float, half>(tdp, seq_len_max, x, cs_prev, h_prev, w, wci, wcf,
                                          wco, b, in_i, in_cs, in_f, in_o, in_ci, in_co, in_h,
                                          cs_grad, h_grad, x_grad, cs_prev_grad, h_prev_grad,
                                          w_grad, wci_grad, wcf_grad, wco_grad, b_grad,
                                          workspace);
    } else {
        block_lstm_grad_impl<float, float>(tdp, seq_len_max, x, cs_prev, h_prev, w, wci, wcf,
                                           wco, b, in_i, in_cs, in_f, in_o, in_ci, in_co, in_h,
                                           cs_grad, h_grad, x_grad, cs_prev_grad, h_prev_grad,
                                           w_grad, wci_grad, wcf_grad, wco_grad, b_grad,
                                           workspace);
    }
}
