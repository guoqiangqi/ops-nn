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

/* One [T,B,W] plane -> padded ws copy, this cluster's rows [r0,r1), this subcore's t parity.
 * A plain function, NOT a lambda: bisheng's device pass does not accept lambdas here. */
template <typename T>
__aicore__ inline void PadTBW(__gm__ T* ws, uint32_t off, AscendC::GlobalTensor<T> src,
                              uint32_t wReal, uint32_t wPad, uint32_t sub, uint32_t r0,
                              uint32_t r1, uint32_t Tsteps, uint32_t B,
                              AscendC::LocalTensor<T>& stage, uint32_t stageElems)
{
    AscendC::GlobalTensor<T> dst;
    dst.SetGlobalBuffer(ws + off);
    /* ⚠ ODD rows: GM row bases (t*B+r)*wReal*esz are NOT 32B-aligned when wReal*esz%32
     * != 0 -- an aligned-chunk read + scalar slide (odda::ReadRowUnaligned). Staging
     * layout (disjoint regions, vector-op-safe):
     *   [0, sE+16)               chunk staging
     *   [sE+16, 2*sE+16)         row destination */
    const bool oddRow = !odda::RowsAligned(wReal, sizeof(T));
    const uint32_t tensEnd = (uint32_t)((size_t)Tsteps * B * wReal * sizeof(T));
    const uint32_t rowDst = stageElems + 16;
    if (oddRow) {
        for (uint32_t t = sub; t < Tsteps; t += 2) {
            for (uint32_t r = r0; r < r1; ++r) {
                odda::ReadRowUnaligned<T>(
                    src, (uint32_t)((size_t)(t * B + r) * wReal * sizeof(T)),
                    wReal, tensEnd, stage[rowDst], stage[0]);
                if (wPad > wReal) {
                    /* scalar tail-zero (base stage[rowDst + wReal] may be unaligned) */
                    for (uint32_t e = wReal; e < wPad; ++e) {
                        stage.SetValue(rowDst + e, static_cast<T>(0));
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                PadOut(dst[(size_t)(t * B + r) * wPad], stage[rowDst], wPad);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
        return;
    }
    for (uint32_t t = sub; t < Tsteps; t += 2) {
        for (uint32_t r = r0; r < r1; ++r) {
            PadIn(stage, src[(size_t)(t * B + r) * wReal], wReal);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (wPad > wReal) {
                AscendC::Duplicate<T>(stage[wReal], static_cast<T>(0), wPad - wReal);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            PadOut(dst[(size_t)(t * B + r) * wPad], stage, wPad);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

/* Phase 0: restage this cluster's share of the REAL inputs into padded ws copies.
 *
 * Partition (no two AIVs write the same byte):
 *   - [T,B,*] tensors (x, the 7 gate planes, cs_grad, h_grad): cluster c pads rows
 *     [blockBase, blockBase+mBlk) of every t; the two subcores split the t range by parity.
 *   - [B,*] tensors (cs_prev, h_prev): same row range, t==0 only; subcore parity of r instead.
 *   - w [I+H,4H] and peep [3,H]: cluster 0 only, sub0 does w, sub1 does peep.
 * Each plane row is read with its REAL length, the tail is zeroed in UB, and the padded row is
 * written with a byte-granular burst -- no access ever touches bytes past the user tensor. */
template <typename T>
__aicore__ inline void PadGradInputs(__gm__ T* ws, const BlockLstmGradTilingData& tdp,
                                     uint32_t cluster, uint32_t sub, uint32_t blockBase,
                                     uint32_t mBlk, uint32_t B, uint32_t I, uint32_t H,
                                     uint32_t padI, uint32_t padH, uint32_t Tsteps,
                                     AscendC::GlobalTensor<T> xReal,
                                     AscendC::GlobalTensor<T> wReal,
                                     AscendC::GlobalTensor<T> wciReal,
                                     AscendC::GlobalTensor<T> wcfReal,
                                     AscendC::GlobalTensor<T> wcoReal,
                                     AscendC::GlobalTensor<T> iReal,
                                     AscendC::GlobalTensor<T> fReal,
                                     AscendC::GlobalTensor<T> oReal,
                                     AscendC::GlobalTensor<T> ciReal,
                                     AscendC::GlobalTensor<T> coReal,
                                     AscendC::GlobalTensor<T> hReal,
                                     AscendC::GlobalTensor<T> csReal,
                                     AscendC::GlobalTensor<T> csGradReal,
                                     AscendC::GlobalTensor<T> hGradReal,
                                     AscendC::GlobalTensor<T> csPrevReal,
                                     AscendC::GlobalTensor<T> hPrevReal)
{
    const uint32_t r0 = blockBase;
    const uint32_t r1 = (blockBase + mBlk < B) ? (blockBase + mBlk) : B;
    const uint32_t wRow = blg::GATES * padH;               // padded w row length
    uint32_t stageElems = (padI > padH) ? padI : padH;
    if (wRow > stageElems) { stageElems = wRow; }
    /* THREE disjoint staging regions for the odd-shape readers (chunk / row dst / w
     * repack out) + chunk overshoot slack. */
    AscendC::LocalTensor<T> stage(AscendC::TPosition::VECCALC, 0,
                                  stageElems * 3 + 32);

    /* the 7 forward gate planes live in ONE padded region [7, T, B, padH], internal order
     * i, f, o, ci, co, h, cs (the order RecVector consumes them in). */
    const uint32_t gateT = (size_t)Tsteps * B * padH;
    PadTBW(ws, tdp.offPadX, xReal, I, padI, sub, r0, r1, Tsteps, B, stage, stageElems);
    PadTBW(ws, tdp.offPadGates + 0 * gateT, iReal, H, padH, sub, r0, r1, Tsteps, B, stage, stageElems);
    PadTBW(ws, tdp.offPadGates + 1 * gateT, fReal, H, padH, sub, r0, r1, Tsteps, B, stage, stageElems);
    PadTBW(ws, tdp.offPadGates + 2 * gateT, oReal, H, padH, sub, r0, r1, Tsteps, B, stage, stageElems);
    PadTBW(ws, tdp.offPadGates + 3 * gateT, ciReal, H, padH, sub, r0, r1, Tsteps, B, stage, stageElems);
    PadTBW(ws, tdp.offPadGates + 4 * gateT, coReal, H, padH, sub, r0, r1, Tsteps, B, stage, stageElems);
    PadTBW(ws, tdp.offPadGates + 5 * gateT, hReal, H, padH, sub, r0, r1, Tsteps, B, stage, stageElems);
    PadTBW(ws, tdp.offPadGates + 6 * gateT, csReal, H, padH, sub, r0, r1, Tsteps, B, stage, stageElems);
    PadTBW(ws, tdp.offPadCsG, csGradReal, H, padH, sub, r0, r1, Tsteps, B, stage, stageElems);
    PadTBW(ws, tdp.offPadHG, hGradReal, H, padH, sub, r0, r1, Tsteps, B, stage, stageElems);

    /* [B, H] pair, rows split by subcore parity. Odd H: chunk read + scalar slide +
     * scalar tail-zero (same oddda discipline as PadTBW). */
    {
        AscendC::GlobalTensor<T> dstC, dstH;
        dstC.SetGlobalBuffer(ws + tdp.offPadCsP);
        dstH.SetGlobalBuffer(ws + tdp.offPadHp);
        const bool oddH = !odda::RowsAligned(H, sizeof(T));
        const uint32_t cspTensEnd = (uint32_t)((size_t)B * H * sizeof(T));
        const uint32_t rowDstC = stageElems + 16;
        for (uint32_t r = r0 + sub; r < r1; r += 2) {
            if (oddH) {
                odda::ReadRowUnaligned<T>(csPrevReal, (uint32_t)((size_t)r * H * sizeof(T)),
                                          H, cspTensEnd, stage[rowDstC], stage[0]);
                for (uint32_t e = H; e < padH; ++e) {
                    stage.SetValue(rowDstC + e, static_cast<T>(0));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                PadOut(dstC[(size_t)r * padH], stage[rowDstC], padH);
                AscendC::PipeBarrier<PIPE_ALL>();
                odda::ReadRowUnaligned<T>(hPrevReal, (uint32_t)((size_t)r * H * sizeof(T)),
                                          H, cspTensEnd, stage[rowDstC], stage[0]);
                for (uint32_t e = H; e < padH; ++e) {
                    stage.SetValue(rowDstC + e, static_cast<T>(0));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                PadOut(dstH[(size_t)r * padH], stage[rowDstC], padH);
                AscendC::PipeBarrier<PIPE_ALL>();
            } else {
                PadIn(stage, csPrevReal[(size_t)r * H], H);
                AscendC::PipeBarrier<PIPE_ALL>();
                if (padH > H) {
                    AscendC::Duplicate<T>(stage[H], static_cast<T>(0), padH - H);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                PadOut(dstC[(size_t)r * padH], stage, padH);
                AscendC::PipeBarrier<PIPE_ALL>();

                PadIn(stage, hPrevReal[(size_t)r * H], H);
                AscendC::PipeBarrier<PIPE_ALL>();
                if (padH > H) {
                    AscendC::Duplicate<T>(stage[H], static_cast<T>(0), padH - H);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                PadOut(dstH[(size_t)r * padH], stage, padH);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }

    if (blockBase == 0) {
        if (sub == 0) {
            /* w: [I+H, 4H] -> [padI+padH, 4*padH].
             * ⚠ ROW MAPPING: real Wx row r (< I) -> padW row r; real Whh row q (= real
             * row I+q) -> padW row padI+q (the K axis carries an I->padI ROW GAP).
             * ⚠ PER-GATE REPACK when padH > H: the raw row is FLAT [g0|g1|g2|g3]; the
             * padded layout needs gate g's H columns at [g*padH, g*padH+H) with zero
             * gaps. Scalar repack into the third staging region, then one aligned row
             * write. (Both bugs measured on the fwd twin: flat copy made gate3 read as
             * zero and gates 1-2 read neighbouring gates' columns.)
             * ⚠ ODD rows (4H*esz % 32 != 0): chunk read + scalar slide. */
            AscendC::GlobalTensor<T> dst;
            dst.SetGlobalBuffer(ws + tdp.offPadW);
            const uint32_t rowsReal = I + H;
            const uint32_t rowsPad = padI + padH;
            const bool oddW = !odda::RowsAligned(blg::GATES * H, sizeof(T));
            const uint32_t wTensEnd =
                (uint32_t)((size_t)rowsReal * blg::GATES * H * sizeof(T));
            const uint32_t rowDstW = stageElems + 16;
            const uint32_t rowOutW = 2 * stageElems + 16;
            for (uint32_t row = 0; row < rowsReal; ++row) {
                const uint32_t dstRow = (row < I) ? row : (padI + (row - I));
                if (oddW) {
                    odda::ReadRowUnaligned<T>(
                        wReal, (uint32_t)((size_t)row * blg::GATES * H * sizeof(T)),
                        blg::GATES * H, wTensEnd, stage[rowDstW], stage[0]);
                } else {
                    PadIn(stage, wReal[(size_t)row * blg::GATES * H], blg::GATES * H);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                const uint32_t srcBase = oddW ? rowDstW : 0;
                if (padH > H) {
                    for (uint32_t g = 0; g < blg::GATES; ++g) {
                        for (uint32_t j = 0; j < H; ++j) {
                            stage.SetValue(rowOutW + g * padH + j,
                                           stage.GetValue(srcBase + g * H + j));
                        }
                        for (uint32_t j = H; j < padH; ++j) {
                            stage.SetValue(rowOutW + g * padH + j, static_cast<T>(0));
                        }
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                    PadOut(dst[(size_t)dstRow * wRow], stage[rowOutW], wRow);
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    PadOut(dst[(size_t)dstRow * wRow], stage[srcBase], wRow);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            /* zero-fill BOTH gaps: rows [I, padI) and [padI+H, padI+padH) */
            AscendC::Duplicate<T>(stage, static_cast<T>(0), wRow);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t row = I; row < padI; ++row) {
                PadOut(dst[(size_t)row * wRow], stage, wRow);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            for (uint32_t row = padI + H; row < rowsPad; ++row) {
                PadOut(dst[(size_t)row * wRow], stage, wRow);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        } else {
            /* peephole weights: [3, H] -> [3, padH] */
            const AscendC::GlobalTensor<T>* src[3] = {&wciReal, &wcfReal, &wcoReal};
            AscendC::GlobalTensor<T> dst;
            dst.SetGlobalBuffer(ws + tdp.offPadPeep);
            for (uint32_t p = 0; p < 3; ++p) {
                PadIn(stage, *src[p], H);            // base aligned, odd length is legal
                AscendC::PipeBarrier<PIPE_ALL>();
                if (padH > H) {
                    /* scalar tail-zero: Duplicate base stage[H] may be unaligned */
                    for (uint32_t e = H; e < padH; ++e) {
                        stage.SetValue(e, static_cast<T>(0));
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                PadOut(dst[p * padH], stage, padH);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

/* The whole operator body for one operand dtype T. */
template <typename T>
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
    const blg::Layout L(B, padI, padH, tdp.timeStep, seqLenEff,
                        tdp.rowsPerBlock, tdp.tChunkX, tdp.iChunk, tdp.tChunkW, tdp.jChunk);

    uint32_t cluster;
    if ASCEND_IS_AIV {
        cluster = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
    } else {
        cluster = AscendC::GetBlockIdx();
    }
    const uint32_t blockBase = cluster * L.mBlk;
    if (blockBase >= L.b) {
        return;
    }

    __gm__ T* ws = (__gm__ T*)workspace;

    AscendC::GlobalTensor<T> xGM, csPrevGM, hPrevGM, wGM, fiGM, fcsGM, ffGM, foGM, fciGM, fcoGM,
        fhGM, csGradGM, hGradGM, dgGM, xhTGM, oXGM, oCspGM, oHpGM, oWGM, oBGM;
    AscendC::GlobalTensor<T> wciGM, wcfGM, wcoGM, oWciG, oWcfG, oWcoG;
    AscendC::GlobalTensor<T> wParGM, bParGM;

    /* REAL user tensors -- read ONLY by phase 0 (PadGradInputs), never by a compute phase. */
    AscendC::GlobalTensor<T> xReal, csPrevReal, hPrevReal, wReal, wciReal, wcfReal, wcoReal;
    AscendC::GlobalTensor<T> iReal, fReal, oReal, ciReal, coReal, hReal, csReal;
    AscendC::GlobalTensor<T> csGradReal, hGradReal;
    xReal.SetGlobalBuffer((__gm__ T*)x);
    csPrevReal.SetGlobalBuffer((__gm__ T*)cs_prev);
    hPrevReal.SetGlobalBuffer((__gm__ T*)h_prev);
    wReal.SetGlobalBuffer((__gm__ T*)w);
    wciReal.SetGlobalBuffer((__gm__ T*)wci);
    wcfReal.SetGlobalBuffer((__gm__ T*)wcf);
    wcoReal.SetGlobalBuffer((__gm__ T*)wco);
    iReal.SetGlobalBuffer((__gm__ T*)in_i);
    fReal.SetGlobalBuffer((__gm__ T*)in_f);
    oReal.SetGlobalBuffer((__gm__ T*)in_o);
    ciReal.SetGlobalBuffer((__gm__ T*)in_ci);
    coReal.SetGlobalBuffer((__gm__ T*)in_co);
    hReal.SetGlobalBuffer((__gm__ T*)in_h);
    csReal.SetGlobalBuffer((__gm__ T*)in_cs);
    csGradReal.SetGlobalBuffer((__gm__ T*)cs_grad);
    hGradReal.SetGlobalBuffer((__gm__ T*)h_grad);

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
     * scatter moves them to the REAL tensors. b_grad / peep grads stay direct (single
     * contiguous writes from aligned bases). */
    oXGM.SetGlobalBuffer(ws + tdp.offXG);
    oCspGM.SetGlobalBuffer(ws + tdp.offCspG);
    oHpGM.SetGlobalBuffer(ws + tdp.offHpG);
    {
        AscendC::GlobalTensor<T> wRedGM;
        wRedGM.SetGlobalBuffer(ws + tdp.offWRed);
        (void)wRedGM;
    }
    oWGM.SetGlobalBuffer((__gm__ T*)w_grad);
    oBGM.SetGlobalBuffer((__gm__ T*)b_grad);
    oWciG.SetGlobalBuffer((__gm__ T*)wci_grad);
    oWcfG.SetGlobalBuffer((__gm__ T*)wcf_grad);
    oWcoG.SetGlobalBuffer((__gm__ T*)wco_grad);

    wParGM.SetGlobalBuffer(ws + tdp.offWPar + (size_t)cluster * (padI + padH) * L.n4);

    AscendC::LocalTensor<T> cUB(AscendC::TPosition::VECOUT, L.recCub, L.rowsMax * L.hid);

    if ASCEND_IS_AIV {
        /* Phase 0: padded restage. padW/padPeep are written by cluster 0 but read by every
         * cluster's cube, so the write must be globally visible before any cube starts --
         * producer flush + grid barrier (the same pair phase C's reduction relies on), then
         * the per-cluster round that gates the cube's first w read. blockDim is B/mBlk
         * exactly, so every launched AIV arrives at the barrier. */
        const uint32_t sub = AscendC::GetSubBlockIdx();
        PadGradInputs(ws, tdp, cluster, sub, blockBase, L.mBlk, B, I, H, padI, padH, tdp.timeStep,
                      xReal, wReal, wciReal, wcfReal, wcoReal, iReal, fReal, oReal, ciReal,
                      coReal, hReal, csReal, csGradReal, hGradReal, csPrevReal, hPrevReal);
        {
            AscendC::GlobalTensor<T> padXGM;
            padXGM.SetGlobalBuffer(ws + tdp.offPadX);
            AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE>(padXGM);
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
        blg::RecCube(wGM, cUB, L, tdp.gateOrder);
        blg::DxCube(wGM, dgGM, blockBase, L, tdp.gateOrder);
#endif
        blg::DwCube(xhTGM, dgGM, blockBase, L);
    }
    if ASCEND_IS_AIV {
        const uint32_t sub = AscendC::GetSubBlockIdx();
        bParGM.SetGlobalBuffer(ws + tdp.offBPar + (size_t)(cluster * 2 + sub) * L.n4);
        AscendC::LocalTensor<T> dbAcc(AscendC::TPosition::VECCALC, L.db, L.n4);
        AscendC::LocalTensor<T> zbuf(AscendC::TPosition::VECCALC, L.zbuf, L.in);
        AscendC::Duplicate<T>(dbAcc, static_cast<T>(0), L.n4);
        AscendC::Duplicate<T>(zbuf, static_cast<T>(0), L.in);
        AscendC::PipeBarrier<PIPE_ALL>();

        if (tdp.usePeephole) {
            const size_t peepOff = (size_t)(cluster * 2 + sub) * 3 * L.hid;
            oWciG.SetGlobalBuffer(ws + tdp.offPeepPar + peepOff);
            oWcfG.SetGlobalBuffer(ws + tdp.offPeepPar + peepOff + L.hid);
            oWcoG.SetGlobalBuffer(ws + tdp.offPeepPar + peepOff + 2 * L.hid);
            AscendC::LocalTensor<T> zero(AscendC::TPosition::VECCALC, L.t3, L.hid);
            AscendC::Duplicate<T>(zero, static_cast<T>(0), L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(oWciG, zero, L.hid);
            AscendC::DataCopy(oWcfG, zero, L.hid);
            AscendC::DataCopy(oWcoG, zero, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

#ifndef BLG_ONLY_C
        blg::RecVector(cUB, ch::DrainStripe(L.mBlk, blg::SPLIT, sub), blockBase, fiGM, fcsGM, ffGM,
                       foGM, fciGM, fcoGM, csPrevGM, csGradGM, hGradGM, dgGM, oCspGM, oHpGM, L,
                       wciGM, wcfGM, wcoGM, oWciG, oWcfG, oWcoG,
                       tdp.usePeephole, tdp.gateOrder, H);

        if (L.seqMax == 0) {
            /* Degenerate: the recurrence never ran, so the cspg/hpg staging planes
             * were never written -- zero them for the scatter. */
            const ch::RowStripe st = ch::DrainStripe(L.mBlk, blg::SPLIT, sub);
            AscendC::Duplicate<T>(zbuf, static_cast<T>(0), L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t r = 0; r < st.count; ++r) {
                PadOut(oCspGM[(size_t)(blockBase + st.base + r) * L.hid], zbuf, L.hid);
                PadOut(oHpGM[(size_t)(blockBase + st.base + r) * L.hid], zbuf, L.hid);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        if (L.seqMax < L.steps) {
            /* x_grad rows beyond seq_len_max are zero (TF semantics) -- zero the PADDED
             * WS rows this stripe owns (the scatter reads only real columns). */
            const ch::RowStripe st = ch::DrainStripe(L.mBlk, blg::SPLIT, sub);
            AscendC::Duplicate<T>(zbuf, static_cast<T>(0), L.in);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t t = L.seqMax; t < L.steps; ++t) {
                for (uint32_t r = 0; r < st.count; ++r) {
                    PadOut(oXGM[(size_t)((t * L.mAll + blockBase + st.base + r) * L.in)],
                           zbuf, L.in);
                }
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        blg::DxVector(oXGM, blockBase, sub, L, I);
#endif
        blg::BuildXhT(xGM, hPrevGM, fhGM, xhTGM, ch::DrainStripe(L.mBlk, blg::SPLIT, sub),
                      blockBase, L);
        blg::DwVector(wParGM, sub, L, tdp.gateOrder);

        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(bParGM, dbAcc, L.n4);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE>(dgGM);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::SyncAll<true>();

        if (cluster == 0 && sub == 0) {
            AscendC::GlobalTensor<T> wsGM;
            wsGM.SetGlobalBuffer(ws);
            AscendC::GlobalTensor<T> wRedGM;
            wRedGM.SetGlobalBuffer(ws + tdp.offWRed);
            blg::ReduceWGrad(wRedGM, wsGM, tdp, L);
            blg::ReduceBGrad(oBGM, wsGM, tdp, L);
            if (tdp.usePeephole) {
                blg::ReducePeepGrad((__gm__ T*)wci_grad, (__gm__ T*)wcf_grad,
                                    (__gm__ T*)wco_grad, wsGM, tdp, L);
            } else {
                AscendC::LocalTensor<T> zero(AscendC::TPosition::VECCALC, L.db, L.hid);
                AscendC::Duplicate<T>(zero, static_cast<T>(0), L.hid);
                AscendC::PipeBarrier<PIPE_ALL>();
                oWciG.SetGlobalBuffer((__gm__ T*)wci_grad);
                oWcfG.SetGlobalBuffer((__gm__ T*)wcf_grad);
                oWcoG.SetGlobalBuffer((__gm__ T*)wco_grad);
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
            AscendC::LocalTensor<T> sbuf(AscendC::TPosition::VECCALC, L.t3, L.n4);
            AscendC::GlobalTensor<T> xgGM, cspgGM, hpgGM, wRedGM;
            xgGM.SetGlobalBuffer((__gm__ T*)x_grad);
            cspgGM.SetGlobalBuffer((__gm__ T*)cs_prev_grad);
            hpgGM.SetGlobalBuffer((__gm__ T*)h_prev_grad);
            wRedGM.SetGlobalBuffer(ws + tdp.offWRed);
            odda::ScatterTensor<T>(xgGM, oXGM, (size_t)tdp.timeStep * B, I, L.in,
                                   0, 0, workerId, workers, sbuf);
            odda::ScatterTensor<T>(cspgGM, oCspGM, B, H, L.hid, 0, 0, workerId, workers, sbuf);
            odda::ScatterTensor<T>(hpgGM, oHpGM, B, H, L.hid, 0, 0, workerId, workers, sbuf);
            odda::ScatterTensor<T>(oWGM, wRedGM, I + H, blg::GATES * H,
                                   blg::GATES * H, I, padI - I, workerId, workers, sbuf);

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
        block_lstm_grad_impl<half>(tdp, seq_len_max, x, cs_prev, h_prev, w, wci, wcf, wco, b,
                                   in_i, in_cs, in_f, in_o, in_ci, in_co, in_h, cs_grad, h_grad,
                                   x_grad, cs_prev_grad, h_prev_grad, w_grad, wci_grad, wcf_grad,
                                   wco_grad, b_grad, workspace);
    } else {
        block_lstm_grad_impl<float>(tdp, seq_len_max, x, cs_prev, h_prev, w, wci, wcf, wco, b,
                                    in_i, in_cs, in_f, in_o, in_ci, in_co, in_h, cs_grad, h_grad,
                                    x_grad, cs_prev_grad, h_prev_grad, w_grad, wci_grad, wcf_grad,
                                    wco_grad, b_grad, workspace);
    }
}
