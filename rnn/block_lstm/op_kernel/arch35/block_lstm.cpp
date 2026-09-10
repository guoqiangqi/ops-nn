/*!
 * \file block_lstm.cpp
 * \brief Kernel entry for unified TF BlockLSTM (V1+V2) -- forward, one launch.
 *
 *   phase 0   pad restage: x/w/b -> zero-padded workspace copies (any I/H)
 *   phase A   igates = x @ w[0:I] + b            (input projection)
 *   phase B   the whole T-step recurrence        (forward loop)
 *   phase C   scatter into the seven TF planes
 *
 * V1+V2 unified via gate_order attribute: "icfo" (V1) / "ifco" (V2).
 * Supports peephole, forget_bias, cell_clip.
 *
 * ⚠ SINGLE TU, TWO DTYPES, RUNTIME DISPATCH -- the layer_norm_v3 / dynamic_rnn style.
 * The dtype rides in TilingData::isFp16 (NOT the tiling key: the binary pipeline
 * compiles both dtype variants through one wrapper, so a dtype-dependent key would
 * stamp the wrong symbols); this entry decodes it and instantiates
 * block_lstm_impl<T> exactly once per dtype.
 *
 * ⚠ WORKSPACE OFFSETS ARE BYTES, and the igates region is ALWAYS fp32 (no fp16
 * round-trip of the x-side pre-activations). See TilingFunc.
 *
 * ⚠ ODD-SHAPE GM ACCESS (Scheme A): every MTE burst's GM start must be 32B-aligned,
 * and every VECTOR instruction's operand base must be 32B-aligned. Odd I/H break both
 * rules for naive per-row access, so phase 0 reads via aligned chunks + scalar slides
 * (odda::ReadRowUnaligned) and phase C writes via a global 32B-segment scatter whose
 * sources are the aligned WS planes (odda / ScatterPlanes below). Aligned shapes take
 * the historical fast paths unchanged.
 */
#include "block_lstm_impl.h"

namespace {

template <typename T>
__aicore__ inline void PadInputsToWs(AscendC::GlobalTensor<T> xGM,
                                     AscendC::GlobalTensor<T> wGM,
                                     AscendC::GlobalTensor<T> bGM,
                                     __gm__ uint8_t* ws, const BlockLstmTilingData& tdp,
                                     uint32_t blockBase, uint32_t mBlk, uint32_t B,
                                     uint32_t I, uint32_t H, uint32_t padI, uint32_t padH,
                                     uint32_t Tsteps);

template <typename T>
__aicore__ inline void ScatterPlanes(uint32_t workerId, uint32_t workers,
                                     AscendC::GlobalTensor<T> hAllGM,
                                     AscendC::GlobalTensor<float> cAllGM,
                                     AscendC::GlobalTensor<T> storeGM,
                                     AscendC::GlobalTensor<T> coAllGM,
                                     AscendC::GlobalTensor<T> outI, AscendC::GlobalTensor<T> outCs,
                                     AscendC::GlobalTensor<T> outF, AscendC::GlobalTensor<T> outO,
                                     AscendC::GlobalTensor<T> outCi,
                                     AscendC::GlobalTensor<T> outCo,
                                     AscendC::GlobalTensor<T> outH,
                                     const fwd::Layout& L, uint32_t seqLenMax,
                                     uint32_t hidReal, uint32_t blockDim);

/* GM <-> UB with a REAL (non-C0-aligned) element count, aligned row bases only. */
template <typename T>
__aicore__ inline void CopyGmReal(AscendC::GlobalTensor<T> gm,
                                  const AscendC::LocalTensor<T>& ub, uint32_t n)
{
    AscendC::DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = n * sizeof(T);
    p.srcStride = 0;
    p.dstStride = 0;
    AscendC::DataCopyPad(gm, ub, p);
}

/* Rows of a PADDED UB plane ([rows, hid]) out to REAL-H GM rows, aligned bases only. */
template <typename T>
__aicore__ inline void CopyRowsReal(AscendC::GlobalTensor<T> gm,
                                    const AscendC::LocalTensor<T>& ub, uint32_t rows,
                                    uint32_t hid, uint32_t hidReal)
{
    AscendC::DataCopyExtParams p;
    p.blockCount = 1;
    p.blockLen = hidReal * sizeof(T);
    p.srcStride = 0;
    p.dstStride = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        AscendC::DataCopyPad(gm[r * hidReal], ub[r * hid], p);
    }
}

/* Phase 0: restage x [T,B,I] -> ws[offPadX] as [T,B,padI], w [I+H,4H] -> ws[offPadW] as
 * [padI+padH, 4*padH], b [4H] -> ws[offPadB] as [4*padH], all tails ZERO-filled.
 *
 * ⚠ ODD I / ODD 4H: per-row GM reads would base at (t*B+r)*I*esz / row*4H*esz -- NOT
 * 32B-aligned. Those rows go through odda::ReadRowUnaligned (aligned chunk + element-
 * aligned scalar slide). All staging regions are disjoint (a vector op whose dst
 * overlaps a src is undefined). Aligned rows keep the plain DataCopyPad path. */
template <typename T>
__aicore__ inline void PadInputsToWs(AscendC::GlobalTensor<T> xGM,
                                     AscendC::GlobalTensor<T> wGM,
                                     AscendC::GlobalTensor<T> bGM,
                                     __gm__ uint8_t* ws, const BlockLstmTilingData& tdp,
                                     uint32_t blockBase, uint32_t mBlk, uint32_t B,
                                     uint32_t I, uint32_t H, uint32_t padI, uint32_t padH,
                                     uint32_t Tsteps)
{
    const uint32_t sub = AscendC::GetSubBlockIdx();
    const uint32_t xRow = padI;
    const uint32_t wRow = fwd::GATES * padH;
    const uint32_t bAll = fwd::GATES * padH;
    uint32_t stageElems = xRow;
    if (wRow > stageElems) { stageElems = wRow; }
    if (bAll > stageElems) { stageElems = bAll; }
    /* Staging regions, every base 32B-ALIGNED IN BYTES (vector-op rule; the old fixed
     * +8/+16 element offsets were aligned at fp32 but NOT at fp16 -- stageZero=136
     * elems = 272B -> the zero-plane Duplicate base was unaligned -> AIV exception on
     * every odd-I fp16 case). Chunk region needs rowElems+16 elems of overshoot. */
    const uint32_t al = 32 / sizeof(T);
    const uint32_t rgnChunk = 0;
    const uint32_t rgnDst = ch::CeilAlign(stageElems + 16, al);
    const uint32_t rgnZero = ch::CeilAlign(rgnDst + stageElems + 16, al);
    const uint32_t stageOdd = ch::CeilAlign(rgnZero + stageElems + 16 + wRow, al);
    AscendC::LocalTensor<T> stage(AscendC::TPosition::VECCALC, 0, stageOdd);
    /* ---- x: this cluster's batch stripe, all t, split by subcore parity of t ---- */
    const uint32_t r0 = blockBase;
    const uint32_t r1 = (blockBase + mBlk < B) ? (blockBase + mBlk) : B;
    const bool oddI = !odda::RowsAligned(I, sizeof(T));
    const uint32_t xTensEnd = (uint32_t)((size_t)Tsteps * B * I * sizeof(T));
    const uint32_t stageZero = rgnZero;
    const uint32_t stageDst = rgnDst;
    for (uint32_t t = sub; t < Tsteps; t += 2) {
        for (uint32_t r = r0; r < r1; ++r) {
            if (oddI) {
                odda::ReadRowUnaligned<T>(xGM, (uint32_t)((size_t)(t * B + r) * I * sizeof(T)),
                                          I, xTensEnd, stage[stageDst],
                                          stage[rgnChunk],
                                          stage[stageZero]);
            } else {
                AscendC::DataCopyExtParams pe;
                pe.blockCount = 1;
                pe.blockLen = I * sizeof(T);      // REAL row length, bytes
                pe.srcStride = 0;
                pe.dstStride = 0;
                AscendC::DataCopyPad(stage, xGM[(size_t)(t * B + r) * I], pe,
                                     AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                     static_cast<T>(0)));
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            const uint32_t rowBase = oddI ? stageDst : 0;
            if (padI > I) {
                /* scalar tail-zero: the base stage[rowBase + I] is unaligned for odd I */
                for (uint32_t e = I; e < padI; ++e) {
                    stage.SetValue(rowBase + e, static_cast<T>(0));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::DataCopyExtParams pw;
            pw.blockCount = 1;
            pw.blockLen = padI * sizeof(T);       // padded row length, bytes
            pw.srcStride = 0;
            pw.dstStride = 0;
            AscendC::GlobalTensor<T> padXGM;
            padXGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offPadX));
            AscendC::DataCopyPad(padXGM[(size_t)(t * B + r) * padI], stage[rowBase], pw);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }

    if (blockBase == 0 && !tdp.wDirect) {
        /* ---- w: [I+H, 4H] -> [padI+padH, 4*padH]. ROW MAPPING: real Wx row r (< I)
         * -> padW row r; real Whh row q (= real row I+q) -> padW row padI+q (the K axis
         * carries an I->padI row GAP; mapping r->r would misplace Whh and leave the gap
         * rows unwritten). ---- */
        if (sub == 0) {
            const uint32_t rowsReal = I + H;
            const uint32_t rowsPad = padI + padH;
            AscendC::GlobalTensor<T> padWGM;
            padWGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offPadW));
            const bool oddW = !odda::RowsAligned(fwd::GATES * H, sizeof(T));
            const uint32_t wTensEnd =
                (uint32_t)((size_t)rowsReal * fwd::GATES * H * sizeof(T));
            const uint32_t stageZeroW = rgnZero;
            const uint32_t stageDstW = rgnDst;
            for (uint32_t row = 0; row < rowsReal; ++row) {
                const uint32_t dstRow = (row < I) ? row : (padI + (row - I));
                if (oddW) {
                    odda::ReadRowUnaligned<T>(
                        wGM, (uint32_t)((size_t)row * fwd::GATES * H * sizeof(T)),
                        fwd::GATES * H, wTensEnd, stage[stageDstW],
                        stage[rgnChunk],
                        stage[stageZeroW]);
                } else {
                    AscendC::DataCopyExtParams pe;
                    pe.blockCount = 1;
                    pe.blockLen = (fwd::GATES * H) * sizeof(T);   // real row: 4*H bytes
                    pe.srcStride = 0;
                    pe.dstStride = 0;
                    AscendC::DataCopyPad(stage, wGM[(size_t)row * fwd::GATES * H], pe,
                                         AscendC::DataCopyPadExtParams<T>(true, 0, 0,
                                                                         static_cast<T>(0)));
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                /* ⚠⚠ PER-GATE REPACK WHEN padH > H. The cube reads gate g's columns at
                 * padW offsets [g*padH, (g+1)*padH) -- a PADDED per-gate layout. The raw
                 * w row is FLAT ([g0's H | g1's H | g2's H | g3's H], no gaps): a flat
                 * copy misaligns every gate but the first (gate3 even lands entirely in
                 * the zero tail -- measured: gate3's projection contribution came out
                 * exactly ZERO, gates 1-2 read neighbouring gates' columns). Scalar
                 * repack into the OTHER staging region (disjoint from the source), then
                 * one aligned row write. When padH == H the flat row IS the padded
                 * layout and the repack is skipped. */
                const uint32_t srcBase = oddW ? stageDstW : rgnChunk;
                const uint32_t dstBase = oddW ? rgnChunk : stageDstW;
                if (padH > H) {
                    for (uint32_t g = 0; g < fwd::GATES; ++g) {
                        for (uint32_t j = 0; j < H; ++j) {
                            stage.SetValue(dstBase + g * padH + j,
                                           stage.GetValue(srcBase + g * H + j));
                        }
                        for (uint32_t j = H; j < padH; ++j) {
                            stage.SetValue(dstBase + g * padH + j, static_cast<T>(0));
                        }
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::DataCopyExtParams pw;
                pw.blockCount = 1;
                pw.blockLen = wRow * sizeof(T);
                pw.srcStride = 0;
                pw.dstStride = 0;
                AscendC::DataCopyPad(padWGM[(size_t)dstRow * wRow],
                                     stage[padH > H ? dstBase : srcBase], pw);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            /* zero-fill BOTH gaps: rows [I, padI) and the tail [padI+H, padI+padH) */
            AscendC::Duplicate<T>(stage, static_cast<T>(0), wRow);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t row = I; row < padI; ++row) {
                AscendC::DataCopyExtParams pwz;
                pwz.blockCount = 1;
                pwz.blockLen = wRow * sizeof(T);
                pwz.srcStride = 0;
                pwz.dstStride = 0;
                AscendC::DataCopyPad(padWGM[(size_t)row * wRow], stage, pwz);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            for (uint32_t row = padI + H; row < rowsPad; ++row) {
                AscendC::DataCopyExtParams pwz;
                pwz.blockCount = 1;
                pwz.blockLen = wRow * sizeof(T);
                pwz.srcStride = 0;
                pwz.dstStride = 0;
                AscendC::DataCopyPad(padWGM[(size_t)row * wRow], stage, pwz);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        } else if (!tdp.bDirect) {
            /* ---- b: [4H] -> [4*padH], gate by gate. Each gate's [H] real slice is
             * read via ReadRowUnaligned (its byte-granular slide handles the g*H*esz
             * base that is unaligned whenever H is odd), tail-zeroed to padH, one
             * padded row out. The staging is TWO compact [padH]-class rows at the LOW
             * end of UB -- the old scheme buffered the whole [4H] tensor and repacked
             * into rows at rgnZero+g*padH, whose write END (12*padH+32 elements) went
             * 2KB past the 256KB physical UB at padH=5464 (measured NO_OUTPUT at
             * H=5457 odd, 2026-09-05). Per-gate staging peaks at ~2*padH elements. */
            AscendC::GlobalTensor<T> padBGM;
            padBGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offPadB));
            const uint32_t bDst = ch::CeilAlign(H + 16, al);      // dst row, past the chunk
            const uint32_t bTensEnd = (uint32_t)((size_t)fwd::GATES * H * sizeof(T));
            for (uint32_t g = 0; g < fwd::GATES; ++g) {
                odda::ReadRowUnaligned<T>(bGM,
                                          (uint32_t)((size_t)g * H * sizeof(T)),
                                          H, bTensEnd, stage[bDst], stage[rgnChunk],
                                          stage[rgnZero]);
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t e = H; e < padH; ++e) {
                    stage.SetValue(bDst + e, static_cast<T>(0));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopyExtParams pw;
                pw.blockCount = 1;
                pw.blockLen = padH * sizeof(T);   // whole padded row, aligned both sides
                pw.srcStride = 0;
                pw.dstStride = 0;
                AscendC::DataCopyPad(padBGM[g * padH], stage[bDst], pw);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

/* Phase C: the seven TF outputs [T, B, H].
 *
 * ALIGNED H (H*esz % 32 == 0): per-worker row blocks, direct aligned copies from the
 * WS planes -- the historical fast path.
 *
 * ODD H: GLOBAL 32B-SEGMENT SCATTER. Row bases r*H*esz are not 32B-aligned, so no
 * per-row MTE write is legal. Each output tensor is partitioned by GLOBAL 32B
 * segments; segment k has ONE owner (k % workers) and its bytes are scalar-gathered
 * from the global ALIGNED WS planes (store / hAll / cAll / coAll). Ownership is
 * global and disjoint; every write is one aligned burst. The WS planes are fully
 * landed before this runs (grid SyncAll in the entry).
 *
 * Steps t >= seqLenMax scatter ZERO into all seven planes (TF contract). */
template <typename T>
__aicore__ inline void ScatterPlanes(uint32_t workerId, uint32_t workers,
                                     AscendC::GlobalTensor<T> hAllGM,
                                     AscendC::GlobalTensor<float> cAllGM,
                                     AscendC::GlobalTensor<T> storeGM,
                                     AscendC::GlobalTensor<T> coAllGM,
                                     AscendC::GlobalTensor<T> outI, AscendC::GlobalTensor<T> outCs,
                                     AscendC::GlobalTensor<T> outF, AscendC::GlobalTensor<T> outO,
                                     AscendC::GlobalTensor<T> outCi,
                                     AscendC::GlobalTensor<T> outCo,
                                     AscendC::GlobalTensor<T> outH,
                                     const fwd::Layout& L, uint32_t seqLenMax,
                                     uint32_t hidReal, uint32_t blockDim)
{
    (void)blockDim;
    /* ⚠ v1.2: the staging lived at L.t1 -- the RESIDENT Layout's byte offset, which
     * is 11 full-width planes deep (44*H bytes at rowsMax=1). Plus its own plane
     * size (4*H) the write END sat at 48*H bytes, which crosses the 256KB PHYSICAL
     * UB (the 248KB CAP_UB is the design cap) at H > 5461 -- H=5456 ends at 261,888
     * and PASSES, H=5504 ends at 264,192 and TRAPS, with everything else (tiles,
     * rounds, data paths, phases, tensor sources) held identical -- the measured
     * 2026-09-04 boundary. Offset 0 is dead after SyncAll (every phase's buffers
     * are done), so the staging sits at the UB base where 4*H fits to H=65536. */
    AscendC::LocalTensor<T> buf(AscendC::TPosition::VECCALC, 0, L.plane);

    const uint32_t esz = sizeof(T);
    const bool oddH = !odda::RowsAligned(hidReal, esz);
    const uint32_t rowsAll = L.steps * L.mAll;             // T*B rows in every plane
    const uint32_t hid = L.hid;

    AscendC::GlobalTensor<T> gate[4] = {outI, outF, outCi, outO};

    if (!oddH) {
        /* FAST PATH: fully-live output (seqLenMax >= steps). The historical per-row
         * loop cost ~10 barriers per row x T*B rows -- at B=16384 that is 160k
         * barriers and minutes of wall clock (the bigB timeouts). Whole-plane
         * strided copies instead: cs/h/co are contiguous [T*B, hid] WS planes, and
         * the store's gate g is a strided column slice. Masked cases (slm < T) keep
         * the per-row loop -- they are the rare shape. */
        if (seqLenMax >= L.steps) {
            /* FAST PATH, per-worker sharded (the unsharded first draft had EVERY
             * worker copy the WHOLE plane set -- blockDim*2 times the work and a
             * 20-minute kernel; measured B=256 25us -> timeout). Each worker owns a
             * contiguous row range of every output plane, same split as the slow
             * path's rowsPer. */
            const uint32_t rowsAll2 = L.steps * L.mAll;
            const uint32_t rowsPer = (rowsAll2 + workers - 1) / workers;
            const uint32_t rBeg2 = workerId * rowsPer;
            const uint32_t rEnd2 = (rBeg2 + rowsPer < rowsAll2) ? (rBeg2 + rowsPer) : rowsAll2;
            /* ⚠ v1.2: the stage holds [chunkRows, hid] and MUST be bounded -- the old
             * [rowsMax, hid] image grew with BOTH mBlk and H (256*H fp32 at B=16384,
             * 3.7MB at H=3584) and overflowed the 256KB physical UB long before any
             * recurrence tile did (measured 2026-09-04, H=5504: 48*H bytes of
             * address went 2KB past the wall). Chunk rows so the stage stays under
             * ~160KB whatever the shape. */
            const uint32_t rowsMax2 = (L.plane / L.hid > 0) ? (L.plane / L.hid) : 1;
            /* fp16 cs staging carries BOTH a T plane and a float widen plane
             * (esz + 4 bytes per element); fp32 only the float plane. */
            const uint32_t capRows = ((160 * 1024) / (esz + 4)) / hid;
            const uint32_t chunkRows = (capRows < rowsMax2) ? capRows : rowsMax2;
            AscendC::LocalTensor<T> stage(AscendC::TPosition::VECCALC, 0,
                                          (chunkRows > 0) ? chunkRows * hid : hid);
            /* gate slices via the PROVEN LoadGatePlane form (strided GM->UB read,
             * the same one the slow path uses per row) + one contiguous write per
             * chunk. The hand-rolled strided DataCopy with blockCount>1 crashed the
             * AIV at B>=1024 (core 37 trap) even though every field matched
             * LoadGatePlane's -- not worth chasing; reuse the known-good form. */
            for (uint32_t g = 0; g < fwd::GATES; ++g) {
                for (uint32_t base = rBeg2; base < rEnd2; base += chunkRows) {
                    const uint32_t cnt = (base + chunkRows < rEnd2) ? chunkRows : (rEnd2 - base);
                    fwd::LoadGatePlane(stage, storeGM[base * fwd::GATES * hid], cnt, hid, g);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopyParams po;
                    po.blockCount = (uint16_t)cnt;
                    po.blockLen = (uint16_t)(hidReal * esz / AscendC::ONE_BLK_SIZE);
                    po.srcStride = 0;
                    po.dstStride = 0;
                    AscendC::DataCopy(gate[g][base * hidReal], stage, po);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            for (uint32_t p = 0; p < 3; ++p) {
                AscendC::GlobalTensor<T> dstP =
                    (p == 0) ? outCs : ((p == 1) ? outH : outCo);
                for (uint32_t base = rBeg2; base < rEnd2; base += chunkRows) {
                    const uint32_t cnt = (base + chunkRows < rEnd2) ? chunkRows : (rEnd2 - base);
                    AscendC::DataCopyParams po;
                    po.blockCount = (uint16_t)cnt;
                    po.blockLen = (uint16_t)(hidReal * esz / AscendC::ONE_BLK_SIZE);
                    po.srcStride = 0;
                    po.dstStride = 0;
                    if (p == 0) {
                        /* cs: the cAll source plane is ALWAYS fp32. fp32 outputs copy
                         * straight; fp16 outputs widen through a float staging placed
                         * right after the T staging (chunk budget above covers both). */
                        AscendC::DataCopyParams psF;
                        psF.blockCount = (uint16_t)cnt;
                        psF.blockLen = (uint16_t)(hid * 4 / AscendC::ONE_BLK_SIZE);
                        psF.srcStride = 0;
                        psF.dstStride = 0;
                        if constexpr (sizeof(T) == 2) {
                            AscendC::LocalTensor<float> stageF(
                                AscendC::TPosition::VECCALC,
                                chunkRows * hid * sizeof(T), chunkRows * hid);
                            AscendC::DataCopy(stageF, cAllGM[(base + L.mAll) * hid], psF);
                            AscendC::PipeBarrier<PIPE_ALL>();
                            AscendC::Cast(stage, stageF, AscendC::RoundMode::CAST_RINT,
                                          cnt * hid);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        } else {
                            AscendC::DataCopy(stage, cAllGM[(base + L.mAll) * hid], psF);
                            AscendC::PipeBarrier<PIPE_ALL>();
                        }
                    } else {
                        AscendC::GlobalTensor<T> srcP = (p == 1) ? hAllGM : coAllGM;
                        AscendC::DataCopy(stage, srcP[(base + L.mAll) * hid], po);
                        AscendC::PipeBarrier<PIPE_ALL>();
                    }
                    AscendC::DataCopy(dstP[base * hidReal], stage, po);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            return;
        }
        const uint32_t rowsPer = (rowsAll + workers - 1) / workers;
        const uint32_t rBeg = workerId * rowsPer;
        const uint32_t rEnd = (rBeg + rowsPer < rowsAll) ? (rBeg + rowsPer) : rowsAll;
        AscendC::DataCopyExtParams pg;
        pg.blockCount = 1;
        pg.blockLen = hidReal * esz;
        pg.srcStride = 0;
        pg.dstStride = 0;
        for (uint32_t row = rBeg; row < rEnd; ++row) {
            const uint32_t t = row / L.mAll;
            const uint32_t rowInB = row - t * L.mAll;
            const uint32_t live = (t < seqLenMax) ? 1u : 0u;
            for (uint32_t g = 0; g < fwd::GATES; ++g) {
                if (live) {
                    fwd::LoadGatePlane(buf, storeGM[(t * L.mAll + rowInB) *
                                                    fwd::GATES * hid],
                                       1, hid, g);
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    AscendC::Duplicate<T>(buf, static_cast<T>(0), hid);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::DataCopyPad(gate[g][row * hidReal], buf, pg);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            const uint32_t slot = (t + 1) * L.mAll + rowInB;
            if (live) {
                /* cAll is fp32: fp16 outputs widen through a float row staging
                 * placed just past buf (buf holds L.plane T-elements). */
                if constexpr (sizeof(T) == 2) {
                    AscendC::LocalTensor<float> bufF(
                        AscendC::TPosition::VECCALC, L.plane * sizeof(T), hid);
                    AscendC::DataCopy(bufF, cAllGM[slot * hid], hid);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Cast(buf, bufF, AscendC::RoundMode::CAST_RINT, hid);
                    AscendC::PipeBarrier<PIPE_ALL>();
                } else {
                    AscendC::DataCopy(buf, cAllGM[slot * hid], hid);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            } else {
                AscendC::Duplicate<T>(buf, static_cast<T>(0), hid);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::DataCopyPad(outCs[row * hidReal], buf, pg);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (live) {
                AscendC::DataCopy(buf, hAllGM[slot * hid], hid);
                AscendC::PipeBarrier<PIPE_ALL>();
            } else {
                AscendC::Duplicate<T>(buf, static_cast<T>(0), hid);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::DataCopyPad(outH[row * hidReal], buf, pg);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (live) {
                AscendC::DataCopy(buf, coAllGM[slot * hid], hid);
                AscendC::PipeBarrier<PIPE_ALL>();
            } else {
                AscendC::Duplicate<T>(buf, static_cast<T>(0), hid);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::DataCopyPad(outCo[row * hidReal], buf, pg);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        return;
    }

    /* ODD-H: global segment scatter. */
    const uint32_t rowB = hidReal * esz;
    const uint32_t totalB = rowsAll * rowB;
    const uint32_t segs = (totalB + 31) / 32;

    for (uint32_t k = workerId; k < segs; k += workers) {
        const uint32_t s = k * 32;
        uint32_t len = 32;
        if (s + len > totalB) {
            len = totalB - s;
        }
        for (uint32_t plane = 0; plane < 8; ++plane) {
            AscendC::GlobalTensor<T> src;
            AscendC::GlobalTensor<T> dst;
            const bool srcIsF32 = (plane == 4);   /* cAll: ALWAYS-fp32 plane */
            if (plane < 4) {
                src = storeGM;
                dst = gate[plane];
            } else if (plane == 4) {
                dst = outCs;
            } else if (plane == 5) {
                src = hAllGM;
                dst = outH;
            } else {
                src = coAllGM;
                dst = outCo;
            }
            uint32_t done = 0;
            while (done < len) {
                const uint32_t absByte = s + done;
                const uint32_t row = absByte / rowB;
                const uint32_t coff = absByte - row * rowB;
                const uint32_t t = row / L.mAll;
                const uint32_t rowInB = row - t * L.mAll;
                const uint32_t take = ((coff + (len - done) <= rowB) ? (len - done)
                                                                     : (rowB - coff));
                const uint32_t takeE = take / esz;
                const uint32_t coffE = coff / esz;
                const uint32_t slot = (plane < 4) ? t : (t + 1);
                const uint32_t live = (t < seqLenMax) ? 1u : 0u;
                const uint32_t wsRow = slot * L.mAll + rowInB;
                for (uint32_t i = 0; i < takeE; ++i) {
                    const uint32_t wsOff = (plane < 4)
                                               ? (wsRow * fwd::GATES * hid + plane * hid +
                                                  coffE + i)
                                               : (wsRow * hid + coffE + i);
                    const T v = live
                                   ? (srcIsF32 ? static_cast<T>(cAllGM.GetValue(wsOff))
                                               : src.GetValue(wsOff))
                                   : static_cast<T>(0);
                    buf.SetValue(done / esz + i, v);
                }
                done += take;
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyExtParams p;
            p.blockCount = 1;
            p.blockLen = len;
            p.srcStride = 0;
            p.dstStride = 0;
            AscendC::DataCopyPad(dst[s / esz], buf, p);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

}   // namespace

/* Everything dtype-agnostic about the entry; T selects the impl instantiation. */
template <typename T>
__aicore__ inline void block_lstm_impl(
    GM_ADDR seq_len_max, GM_ADDR x, GM_ADDR cs_prev, GM_ADDR h_prev, GM_ADDR w, GM_ADDR wci,
    GM_ADDR wcf, GM_ADDR wco, GM_ADDR b, GM_ADDR out_i, GM_ADDR out_cs, GM_ADDR out_f,
    GM_ADDR out_o, GM_ADDR out_ci, GM_ADDR out_co, GM_ADDR out_h, GM_ADDR workspace,
    GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(BlockLstmTilingData);
    GET_TILING_DATA_WITH_STRUCT(BlockLstmTilingData, tdp, tiling);
    AscendC::InitSocState();

    const uint32_t B = tdp.batch, I = tdp.inputSize, H = tdp.hiddenSize;
    const uint32_t Tsteps = tdp.timeStep;
    const uint32_t padI = tdp.padI, padH = tdp.padH;
    const uint32_t mBlk = tdp.rowsPerBlock;

    uint32_t cluster;
    if ASCEND_IS_AIV {
        cluster = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
    } else {
        cluster = AscendC::GetBlockIdx();
    }
    const uint32_t blockBase = cluster * mBlk;
    if (blockBase >= B) {
        return;
    }

    /* Workspace offsets are BYTES (see TilingFunc); igates is ALWAYS fp32. */
    __gm__ uint8_t* ws = (__gm__ uint8_t*)workspace;

    AscendC::GlobalTensor<T> xGM, wGM, bGM;
    AscendC::GlobalTensor<T> h0GM, c0GM, hAllGM, storeGM;
    AscendC::GlobalTensor<float> cAllGM;   /* ALWAYS-fp32 carry plane */
    AscendC::GlobalTensor<float> igGM;
    AscendC::GlobalTensor<T> wciGM, wcfGM, wcoGM;
    AscendC::GlobalTensor<T> oI, oCs, oF, oO, oCi, oCo, oH;
    xGM.SetGlobalBuffer((__gm__ T*)x);
    wGM.SetGlobalBuffer((__gm__ T*)w);
    bGM.SetGlobalBuffer((__gm__ T*)b);
    h0GM.SetGlobalBuffer((__gm__ T*)h_prev);
    c0GM.SetGlobalBuffer((__gm__ T*)cs_prev);
    igGM.SetGlobalBuffer((__gm__ float*)(ws + tdp.offIgates));
    hAllGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offHAll));
    cAllGM.SetGlobalBuffer((__gm__ float*)(ws + tdp.offCAll));
    storeGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offStore));
    wciGM.SetGlobalBuffer((__gm__ T*)wci);
    wcfGM.SetGlobalBuffer((__gm__ T*)wcf);
    wcoGM.SetGlobalBuffer((__gm__ T*)wco);
    oI.SetGlobalBuffer((__gm__ T*)out_i);
    oCs.SetGlobalBuffer((__gm__ T*)out_cs);
    oF.SetGlobalBuffer((__gm__ T*)out_f);
    oO.SetGlobalBuffer((__gm__ T*)out_o);
    oCi.SetGlobalBuffer((__gm__ T*)out_ci);
    oCo.SetGlobalBuffer((__gm__ T*)out_co);
    oH.SetGlobalBuffer((__gm__ T*)out_h);

    const proj::Layout PL(mBlk, tdp.tChunk, tdp.kChunk, padI, padH, B, Tsteps, sizeof(T));
    const fwd::Layout L(B, padH, Tsteps, mBlk, sizeof(T));
    /* SlabLayout ctor takes the CHUNK row count (rowChunkB) -- under tiledB the
     * recurrence runs in row chunks of rowChunkB and the loop body iterates chunks
     * around a per-chunk layout. Under !tiledB the field is 0 and SL is unused. */
    /* ⚠ mAll = B: the slab loop's GM addressing strides by the FULL batch per
     * timestep (see VectorLoopSlab's sOff/oOff note). */
    const fwd::SlabLayout SL(tdp.tiledB ? tdp.rowChunkB : mBlk, padH, Tsteps,
                             tdp.tiledB ? tdp.hSlabB : padH,
                             tdp.tiledB ? tdp.kTileB : padH, sizeof(T), B);

    if ASCEND_IS_AIV {
        /* Phase 0: restage x/w/b into padded workspace copies -- ONLY where padding is
         * actually needed. The direct flags (v1.1) cover the aligned cases: xDirect
         * (every x row already padI-wide and 32B-aligned), wDirect (w rows and the 4H
         * columns both aligned -> the wave loops read w's own per-gate columns at
         * g*H... which ARE the padded layout), bDirect (4H row already aligned). */
        if (!tdp.xDirect || !tdp.wDirect || !tdp.bDirect) {
            PadInputsToWs(xGM, wGM, bGM, ws, tdp, blockBase, mBlk, B, I, H, padI, padH,
                          Tsteps);
        }
        {
            AscendC::GlobalTensor<T> padXGM;
            padXGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offPadX));
            AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE>(padXGM);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        /* Per-cluster round: the cube may now read padX (this cluster's rows) and
         * padW/padB (globally landed). Every AIV rides it -- the flag is a barrier
         * that needs both subcores. */
        sh::VecSignalCube();
        sh::VecWaitCube();
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    if ASCEND_IS_AIC {
        /* Cube counterpart of the phase-0 round. */
        sh::CubeWaitVec();
        sh::CubeSignalVec();
        AscendC::GlobalTensor<T> padXGM, padWGM, padBGM;
        padXGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offPadX));
        padWGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offPadW));
        padBGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offPadB));
        /* The wave loops read the user tensors directly under the direct flags; the
         * padded workspace copies only exist where the flags are clear. */
        AscendC::GlobalTensor<T>& xSrc = tdp.xDirect ? xGM : padXGM;
        AscendC::GlobalTensor<T>& wSrc = tdp.wDirect ? wGM : padWGM;
        AscendC::GlobalTensor<T>& bSrc = tdp.bDirect ? bGM : padBGM;
        if (tdp.concatAB) {
            /* EXPERIMENT (temporary): TF structure -- ONE per-step [x_t|h_{t-1}]@W
             * GEMM replaces Phase A + Phase B + the vector Add merge. */
            fwd::CubeLoopConcat<T>(xSrc, wSrc, bSrc, L, padI, tdp.kChunk, blockBase);
        } else {
        if (!tdp.tiledA) {
            proj::CubeProject(xSrc, wSrc, bSrc, blockBase, PL);
            proj::CubeBoundary();
        } else {
            proj::WaveLayout WL(tdp.mWaveA, tdp.kTileA, tdp.nTileA, padI, padH, sizeof(T));
            proj::CubeProjectWaves(xSrc, wSrc, bSrc, blockBase, B, Tsteps, mBlk, WL);
            proj::CubeBoundary();
        }
        AscendC::GlobalTensor<T> wHhT;
        if (tdp.wDirect) {
            /* User w directly: the Whh block starts at row I (past Wx), row stride is
             * the REAL 4*H -- which equals 4*padH because wDirect implies padH == H. */
            wHhT.SetGlobalBuffer((__gm__ T*)w + (size_t)I * fwd::GATES * H);
        } else {
            wHhT.SetGlobalBuffer((__gm__ T*)(ws + tdp.offPadW +
                                   (size_t)padI * fwd::GATES * padH * sizeof(T)));
        }
        if (!tdp.tiledB) {
            fwd::CubeLoop(wHhT, L);
        } else {
            /* v1.2: the slab loop's A side reads h_{t-1} from the hAll WS plane (slot
             * t) -- no L1 feedback tile. hAllGM is the [T+1, B, padH] view the vector
             * half already stores into. */
            AscendC::GlobalTensor<T> hAllT;
            hAllT.SetGlobalBuffer((__gm__ T*)(ws + tdp.offHAll));
            fwd::CubeLoopSlab(wHhT, hAllT, SL, Tsteps, mBlk, blockBase);
        }
        }
        /* ARRIVE at the pre-scatter grid barrier from the cube side too: SyncAll is a
         * WHOLE-GRID fence, and an AIC that has simply exited does not count as
         * arrived -- the AIVs' barrier would break early and the odd-shape scatter
         * would read half-landed WS rows from other clusters (measured: per-run
         * varying wrong outputs). */
        AscendC::SyncAll<true>();
    }
    if ASCEND_IS_AIV {
        /* ⚠ seq_len_max is read from the RUNTIME INPUT TENSOR, not TilingData: the
         * tiling-side GetInputTensor(0)->GetData() read does not see device-side input
         * data in every launch path (measured: TTK dyn compilation left it at the T
         * default while the real input held 37 -- every dead-step output then carried
         * live values). A scalar GM load works in every path; clamp to [0, T].
         * ⚠ FALLBACK TO TilingData.seqLenMax: under GEIR the seq_len_max input is fed
         * as a kPlacementHost Const node -- the DEVICE-side GM read lands on
         * garbage/unmapped memory and the clamp rejects it (measured: seq_lt_narrow,
         * slm=2, T=4 -- outputs at t=2,3 carried live values). The tiling pass DOES
         * see the Const's value on that path, so tdp.seqLenMax is the right fallback
         * whenever the GM read fails the clamp. Priority stays: real GM value first
         * (dynamic feeds), tiling value second (host-Const feeds). */
        uint32_t seqLen = tdp.seqLenMax;
        {
            AscendC::GlobalTensor<int64_t> slmGM;
            slmGM.SetGlobalBuffer((__gm__ int64_t*)seq_len_max);
            const int64_t v = slmGM.GetValue(0);
            if (v >= 0 && v <= (int64_t)Tsteps) {
                seqLen = (uint32_t)v;
            }
        }
        /* Phase A vector half: resident or wave, per tdp.tiledA. Under concatAB there
         * is no separate Phase A output to scatter -- skip the whole block. */
        if (!tdp.concatAB) {
        if (!tdp.tiledA) {
            proj::VectorProject(igGM, blockBase, PL);
            proj::VectorBoundary();
        } else {
            proj::WaveLayout WL(tdp.mWaveA, tdp.kTileA, tdp.nTileA, padI, padH, sizeof(T));
            proj::VectorProjectWaves(igGM, blockBase, B, Tsteps, mBlk, WL);
            proj::VectorBoundary();
        }
        }
        AscendC::GlobalTensor<T> coAllGM;
        coAllGM.SetGlobalBuffer((__gm__ T*)(ws + tdp.offCo));
        /* ⚠ slab mode needs the CHUNK-relative stripe (SL.m = rowChunkB), not the
         * cluster's full mBlk: the slab planes are [rowChunkB, ...] and a full-mBlk
         * stripe would read past every plane (timeout/trap on device). */
        const ch::RowStripe stripe = ch::DrainStripe(
            tdp.tiledB ? SL.m : L.m, fwd::SPLIT,
            AscendC::GetSubBlockIdx());
        if (!tdp.tiledB) {
            fwd::VectorLoop(stripe, blockBase, igGM, coAllGM, h0GM, c0GM, hAllGM, cAllGM, storeGM,
                            oCo, 1, L, wciGM, wcfGM, wcoGM,
                            tdp.forgetBias, tdp.cellClip, tdp.usePeephole, tdp.gateOrder, H,
                            tdp.concatAB);
        } else {
            fwd::VectorLoopSlab(stripe, blockBase, igGM, coAllGM, h0GM, c0GM, hAllGM, cAllGM,
                                storeGM, oCo, 1, SL, mBlk, wciGM, wcfGM, wcoGM,
                                tdp.forgetBias, tdp.cellClip, tdp.usePeephole, tdp.gateOrder, H);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::SyncAll<true>();
        const uint32_t workerId = cluster * 2 + AscendC::GetSubBlockIdx();
        const uint32_t workers = tdp.blockDim * 2;
        ScatterPlanes(workerId, workers, hAllGM, cAllGM, storeGM, coAllGM,
                      oI, oCs, oF, oO, oCi, oCo, oH, L, seqLen, H, tdp.blockDim);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void block_lstm(
    GM_ADDR seq_len_max, GM_ADDR x, GM_ADDR cs_prev, GM_ADDR h_prev, GM_ADDR w, GM_ADDR wci,
    GM_ADDR wcf, GM_ADDR wco, GM_ADDR b, GM_ADDR out_i, GM_ADDR out_cs, GM_ADDR out_f,
    GM_ADDR out_o, GM_ADDR out_ci, GM_ADDR out_co, GM_ADDR out_h, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(BlockLstmTilingData);
    GET_TILING_DATA_WITH_STRUCT(BlockLstmTilingData, tdp, tiling);
    AscendC::InitSocState();

    /* The dtype rides in TilingData::isFp16 (NOT the tiling key). This dispatch is the
     * ONLY dtype decision point; both template instantiations live in this single TU. */
    if (tdp.isFp16 != 0) {
        block_lstm_impl<half>(seq_len_max, x, cs_prev, h_prev, w, wci, wcf, wco, b,
                              out_i, out_cs, out_f, out_o, out_ci, out_co, out_h,
                              workspace, tiling);
    } else {
        block_lstm_impl<float>(seq_len_max, x, cs_prev, h_prev, w, wci, wcf, wco, b,
                               out_i, out_cs, out_f, out_o, out_ci, out_co, out_h,
                               workspace, tiling);
    }
}
