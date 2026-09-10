/*!
 * \file block_lstm_grad_tiling.h
 * \brief TilingData + on-chip budget + backward Layout. Ascend 950PR (dav_3510).
 * Merged from onchip_budget.h, blstm_grad_layout.h, block_lstm_grad_tiling.h.
 * No AscendC dependency -- safe for op_host (g++) and op_kernel (bisheng).
 */
#ifndef BLOCK_LSTM_GRAD_TILING_H
#define BLOCK_LSTM_GRAD_TILING_H

#include <cstdint>

/* onchip_budget.h -- the on-chip capacities and the pure-scalar layout arithmetic built on them.
 *
 * WHY THIS IS A SEPARATE HEADER FROM cube_helper.h
 * -----------------------------------------------
 * The host has to compute the SAME buffer layout the kernel does, so it can refuse a shape before
 * launching rather than let the kernel overflow a buffer on chip -- the one failure mode with no
 * error message at all. `CH_BOTH` (below) already lets one definition serve both passes of a
 * bisheng-compiled `.asc`.
 *
 * ⚠ But an operator's `op_host` is compiled by **g++**, not by bisheng, and cube_helper.h includes
 * `kernel_operator.h` unconditionally. So a host that lives outside the `.asc` cannot reach that
 * arithmetic at all, and would have to keep its own copy -- which is precisely the drift this
 * mechanism exists to prevent. Everything in this file is plain C++ with no AscendC dependency, so
 * BOTH kinds of host can include it.
 *
 * Nothing here may acquire an AscendC dependency. If something needs one, it belongs in
 * cube_helper.h instead.
 */

#include <cstdint>

#ifndef CH_NAMESPACE_DEFINED
#define CH_NAMESPACE_DEFINED
namespace ch {

/* ⚠ HOW ONE PIECE OF ARITHMETIC SERVES BOTH THE KERNEL AND THE HOST.
 *
 * bisheng compiles each .asc TWICE -- a device pass with __CCE_AICORE__ defined, then a host pass.
 * A plain function is implicitly __host__ and CANNOT be called from a __global__ __aicore__ body
 * ("call to __host__ function from __global__ __aicore__ function"), while an __aicore__ function
 * is harmless to merely define on the host pass. The asymmetry is one-directional, so this macro
 * gives each pass the decoration it needs from a SINGLE definition. */
#ifdef __CCE_AICORE__
#define CH_BOTH __aicore__ inline
#else
#define CH_BOTH inline
#endif

constexpr uint32_t CUBE_BLOCK = 16;     // the M-side fractal edge -- NOT type dependent
constexpr uint32_t C0_BYTES = 32;       // ⚠ BYTES. AscendC also has a `C0_SIZE = 16` in
                                        // matmul_tiling_base.h which is in ELEMENTS and assumes
                                        // a 2-byte type. Always annotate the unit.
constexpr uint32_t BT_ALIGN = 64;       // bias-table burst granularity

/* On-chip capacities for dav_3510, from the toolkit's own header rather than from memory:
 * $ASCEND_HOME_PATH/<arch>/include/pto/common/buffer_limits.hpp, PTO_NPU_ARCH_A5 branch.
 * ⚠ L0C is 256KB on Ascend 950PR but only 128KB on A2/A3 -- one more thing that does not port backwards. */
constexpr uint32_t CAP_L1 = 512 * 1024;
constexpr uint32_t CAP_L0A = 64 * 1024;
constexpr uint32_t CAP_L0B = 64 * 1024;
constexpr uint32_t CAP_L0C = 256 * 1024;
constexpr uint32_t CAP_BT = 4 * 1024;
constexpr uint32_t CAP_UB = 248 * 1024;   // per AIV, and there are two of them

CH_BOTH uint32_t CeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
CH_BOTH uint32_t CeilAlign(uint32_t a, uint32_t b) { return CeilDiv(a, b) * b; }

/* C0 in ELEMENTS for T. This is the one place the fractal's type dependence lives. */
template <typename T>
CH_BOTH constexpr uint32_t C0() { return C0_BYTES / sizeof(T); }

/* ---------------------------------------------------------------------------------------------
 * Bump -- runtime layout of one on-chip buffer.
 *
 * With compile-time shapes the offsets were a column of `constexpr` expressions, each of which had
 * to be right by inspection. With runtime shapes they must be computed, and an offset that is one
 * plane short ALIASES TWO BUFFERS SILENTLY. A bump allocator makes that unrepresentable, and its
 * high-water mark `cur` is exactly what the capacity check needs -- so the check reads the real
 * layout instead of a re-derivation of it.
 *
 * ⚠ Every allocation is rounded up to 32 BYTES. The DataCopy family expresses lengths and strides
 * in 32-byte blocks, so a tensor that does not start on that boundary shifts by a whole block.
 * ------------------------------------------------------------------------------------------- */
struct Bump {
    uint32_t cur;

    CH_BOTH explicit Bump(uint32_t base = 0) : cur(base) {}
    CH_BOTH uint32_t Take(uint32_t bytes)
    {
        uint32_t o = cur;
        cur += CeilAlign(bytes, C0_BYTES);
        return o;
    }
    // convenience: `elems` of T
    template <typename T>
    CH_BOTH uint32_t TakeT(uint32_t elems)
    {
        return Take(elems * sizeof(T));
    }
};

}   // namespace ch
#endif  // CH_NAMESPACE_DEFINED

/* blstm_grad_layout.h -- the whole on-chip budget of BlockLstmGradV2, in one object.
 *
 * Pure scalar arithmetic (onchip_budget.h only, no AscendC), so the **g++-compiled** `op_host` and
 * the **bisheng-compiled** kernel construct THE SAME object. `ok` is the refuse decision, and it
 * reads this layout rather than a re-derivation of it -- two capacity formulas drifting apart is a
 * silent on-chip overflow, the one failure mode with no diagnostic anywhere.
 *
 * THE THREE PHASES, AND WHY THEY SHARE L1
 * ---------------------------------------
 *   A  reverse recurrence   dG[t] and the dh/dcs carries        W_hh resident, T steps
 *   B  dX = dG @ w[0:I]^T                                       per-row, no reduction
 *   C  dW += xh^T @ dG,  db += sum dG                           ⚠ reduces ACROSS clusters
 *
 * They run in sequence, so each lays its L1 (and its scratch UB, and its L0C) out from offset 0
 * and the budget is the **max**, not the sum. Summing them would refuse shapes that in fact run.
 *
 * ⚠ ONE UB REGION SURVIVES ALL THREE: `db`, the per-cluster bias accumulator. It is written in
 * phase A and flushed after phase C, so it sits BELOW every phase's scratch and is the only thing
 * that may not be reused.
 *
 * ⚠⚠ THE B-SIDE TRANSPOSES ARE FREE, THE A-SIDE ONE IS NOT. TF's fused `w [I+H, 4H]` is exactly
 * the `[N, K]` the B operand of both the recurrence and dX wants, and `ch::SplitBFromNK` takes that
 * transpose inside the L1 -> L0B move -- so `w` is never copied. The mirror of that loader, into
 * L0A, DOES NOT EXIST on this part (measured; see cube_helper.h), so phase C's A operand `xh^T`
 * has to be materialised. Workspace is therefore `dG [T, B, 4H]` PLUS `xh^T`, one slice per
 * cluster.
 */


namespace blg {

constexpr uint32_t GATES = 4;
constexpr uint32_t C0F = ch::C0_BYTES / sizeof(float);
constexpr bool SPLIT = true;             // the Fixpipe M split; matches ch::DrainStripe everywhere
constexpr uint32_t MAX_CLUSTERS = 32;

/* NZ tile footprint in ELEMENTS for a [rows, cols] matrix. The single place this formula lives. */
CH_BOTH uint32_t NzElems(uint32_t rows, uint32_t cols)
{
    return ch::CeilDiv(cols, C0F) * ch::CeilAlign(rows, ch::CUBE_BLOCK) * C0F;
}
/* L0 footprint of a TRANSPOSED load (ch::SplitAFromKM / ch::SplitB): whole 16x16 fractals both ways. */
CH_BOTH uint32_t TransElems(uint32_t k, uint32_t m)
{
    return ch::CeilAlign(k, ch::CUBE_BLOCK) * ch::CeilAlign(m, ch::CUBE_BLOCK);
}
CH_BOTH uint32_t Max2(uint32_t a, uint32_t b) { return (a > b) ? a : b; }

/* v1.4 -- the measured wedge ladder, shared by every streamed/chunked width below. A chunk
 * of width 64 (and, on suspicion, 96) in a K-streamed or N-slabbed cube loop wedges the
 * hardware at mBlk==32: measured 2026-09-04, see the phase-A note for the full evidence.
 * Walks the width down until neither the full chunk nor the chunk-loop TAIL lands on the
 * blacklist. Returns 0 when no legal width remains. */
CH_BOTH uint32_t WedgeSafeWidth(uint32_t cap, uint32_t total)
{
    const auto wedged = [](uint32_t w) { return w == 64 || w == 96; };
    uint32_t kc = cap;
    while (kc >= C0F && (wedged(kc) || wedged(total - (total / kc) * kc))) {
        kc -= C0F;
    }
    return (kc >= C0F) ? kc : 0;
}

struct Layout {
    uint32_t b, in, hid, steps, seqMax;
    uint32_t mAll;                       // FULL batch -- the GM row stride
    uint32_t mBlk, rowsMax, plane;       // ONE CHUNK's rows (UB-feasible); one AIV's share of them
    uint32_t mClus, rowChunks;           // v1.2: a cluster's FULL rows (mBlk*rowChunks) and the
                                         // chunk count the phases iterate internally to cover them
    uint32_t n4;                         // 4H, the gate-minor width

    /* ---- phase A: the recurrence ---- */
    uint32_t recA1, recA2, recB, recC;   // element counts
    uint32_t recBOff[GATES], recL1;
    uint32_t recKC;                      // v1.3: phase-A K-chunk width (== hid on the resident path)
    bool recStream;                      // v1.3: 1 = W_hh streams per (t, gate, K-chunk), not resident
    /* v1.5 H-slabbed recurrence: the OUTPUT h axis is split into recHS slabs so that the
     * eleven [rowsMax, H] vector planes, the drain tile and the db accumulator all stop
     * scaling with H; dG crosses to the cube through the WS plane (the L1 feedback tile
     * is gone) and W_hh pairs stream as [recHS, recKC] rectangles. Valid when recSlab. */
    uint32_t recHS, recKC2;              // output slab width; pair-K chunk width
    bool recSlab;

    /* ---- phase B: dX ---- */
    uint32_t tcX, iChunk, mX, rowsMaxX;
    uint32_t dxA1, dxA2, dxB, dxC;
    uint32_t dxBOff[GATES], dxL1;
    uint32_t dxKC;                       // v1.4: streamed K-chunk width (valid when dxStream)
    bool dxStream;                       // v1.4: 1 = B streams per (i0, t, gate, K-chunk) from GM

    /* ---- phase C: dW ---- */
    uint32_t tcW, jChunk, kW;
    uint32_t kRow;                       // dW's K-SEGMENT width: the (t,row) reduction is walked
                                         // in segments of at most kRow rows (greedy split, every
                                         // segment >= C0F once kW > kRow). kW stays the FULL K
                                         // extent one (t0, gate) round covers; kW > 16 shapes
                                         // (row-chunked clusters) budget their tiles at kRow.
    uint32_t kTot;                       // T*mClus -- the flattened (t, b) extent ONE CLUSTER owns,
                                         // i.e. the row pitch of its xh^T slice (all its chunks)
    /* ⚠ dwB1 (the L1 tile) and dwB2 (the L0B tile) are DIFFERENT NUMBERS. Phase C's B side goes
     * through the TRANSPOSING load, which fills whole 16x16 fractals in both directions while the
     * NZ tile it reads is c0-granular in K. They coincide whenever H is a multiple of 16, which is
     * every shape we run -- so conflating them would be correct here and silently short at the
     * first H that is 8 mod 16. */
    uint32_t dwA1, dwA2, dwB1, dwB2, dwC;
    uint32_t dwBOff, dwL1;
    uint32_t dwNS;                       // v1.4: N-slab width (valid when dwSlab)
    bool dwSlab;                         // v1.4: 1 = dW's gate-N is slabbed (round per (j0, g, ns))

    /* ---- UB ---- */
    uint32_t recCub;                     // phase A's drain destination [rowsMax, H]
    uint32_t recSplit;                   // v1.5.2: K-segment count of the recurrence GEMM's
                                         // split-K (non-slab only; 1 = single chain). The cube
                                         // drains per segment into recCub[seg] and the AIV
                                         // tree-adds the segments -- cuts the sequential-K
                                         // rounding depth (measured 2026-09-08: f_062/f_183's
                                         // dx/dh_prev rmse_ratio 2.2-4.6 vs the GPU party).
    uint32_t dxSplit;                    // v1.5.2: same for the dX GEMM (dxCub[seg])
    uint32_t xtmp, xgat;                 // xh^T staging: [rowsMax, max(I,H)] and a [rowsMax] gather
    uint32_t db;                         // [GATES*H] -- survives all three phases
    uint32_t zbuf;                       // max(I, H) zeros -- ditto
    uint32_t dh, dc, cprev, gi, gf, gg, go, gco, t1, t2, t3;   // phase A planes
    uint32_t dwci, dwcf, dwco, wciUB, wcfUB, wcoUB;            // peephole grad accumulators + weights
    uint32_t dxCub;                      // phase B drain  [rowsMaxX, iChunk]
    uint32_t dwCub;                      // phase C drain  [ceil(jChunk/2), H]

    uint32_t l1Bytes, l0aBytes, l0bBytes, l0cBytes, ubBytes;
    bool ok;

    CH_BOTH Layout(uint32_t bIn, uint32_t iIn, uint32_t hIn, uint32_t tIn, uint32_t smIn,
                   uint32_t mBlkIn, uint32_t tcXIn, uint32_t iChunkIn, uint32_t tcWIn,
                   uint32_t jChunkIn, uint32_t mClusIn = 0, uint32_t rowChunksIn = 1,
                   uint32_t recKCIn = 0)
        : b(bIn), in(iIn), hid(hIn), steps(tIn), seqMax(smIn), mAll(bIn), mBlk(mBlkIn),
          mClus(mClusIn ? mClusIn : mBlkIn), rowChunks(rowChunksIn ? rowChunksIn : 1),
          n4(GATES * hIn), tcX(tcXIn), iChunk(iChunkIn), tcW(tcWIn), jChunk(jChunkIn), ok(false)
    {
        if (b == 0 || in == 0 || hid == 0 || steps == 0 || mBlk == 0 || tcX == 0 || iChunk == 0 ||
            tcW == 0 || jChunk == 0) {
            return;
        }
        /* ⚠ Both model constants must be C0-aligned. Not a shortcut: every strided UB copy states
         * its row pitch in 32-BYTE BLOCKS, and c0 elements is exactly one block, so a pitch that is
         * not a multiple of c0 is not expressible -- row 0 comes out right and the rest is garbage.
         * The host pads the weights instead; see the tail contract in cube_helper.h. */
        if (in % C0F != 0 || hid % C0F != 0 || b % mBlk != 0 || mClus % mBlk != 0) {
            return;
        }
        rowsMax = SPLIT ? ch::CeilDiv(mBlk, 2) : mBlk;
        plane = rowsMax * hid;
        mX = tcX * mBlk;
        rowsMaxX = SPLIT ? ch::CeilDiv(mX, 2) : mX;
        /* dW's K axis is the CLUSTER's (t, row) extent, not one chunk's: the phase-C
         * GEMM reduces over all rows a cluster owns (its output is row-independent), so
         * chunked execution still runs ONE K pass per cluster at kW = tcW*mClus. v1.0
         * (mClus == mBlk) is unchanged by construction. This also keeps every chunked
         * K above the fractal width (mClus >= 2 whenever chunking is even possible),
         * which a per-chunk kW = tcW*mBlk could not (tcW*T < C0F corrupted w_grad,
         * measured 2026-09-05). */
        kW = tcW * mClus;
        kTot = steps * mClus;

        /* ---- phase A -----------------------------------------------------------------------
         * Per gate: A = dG_t[:, gH:(g+1)H] (a column block of the shared [mBlk, 4H] L1 tile the
         * AIVs feed back), B = w[I:][:, gH:(g+1)H] read as [N=H, K=H]. Four Mmads accumulate the
         * four gates into ONE L0C tile, exactly as the torch-side backward already does.
         * v1.3 K-streaming: the whole-gate [H, H] tile overflows L0B from fp32 H=144 up (NzElems
         * scales with H^2 against a 64 KB cap; H=128 sits on it exactly). When it does not fit,
         * W_hh stops being L1-resident entirely and streams from GM per (timestep, gate,
         * K-chunk) -- the TF-shaped loop, which re-reads W every step by construction. The
         * resident path is the exact v1.2 code and every shape it served stays on it UNCHANGED. */
        recA1 = NzElems(mBlk, n4);
        recC = ch::CeilAlign(mBlk, ch::CUBE_BLOCK) * ch::CeilAlign(hid, ch::CUBE_BLOCK);
        {
            ch::Bump l1;
            const uint32_t recBFull = NzElems(hid, hid);  // [N=H, K=H]; same footprint either way
            if (recBFull * sizeof(float) <= ch::CAP_L0B &&
                (GATES * recBFull) * sizeof(float) <= ch::CAP_L1 - recA1 * sizeof(float)) {
                recStream = false;
                recSlab = false;
                recHS = 0;
                recKC2 = 0;
                recKC = hid;
                recA2 = NzElems(mBlk, hid);
                recB = recBFull;
                l1.TakeT<float>(recA1);                   // the shared A tile at offset 0
                for (uint32_t g = 0; g < GATES; ++g) {
                    recBOff[g] = l1.TakeT<float>(recB);   // W_hh, gate by gate, RESIDENT
                }
            } else {
                /* v1.5 gate: the streamed (v1.3) mode still keeps the WHOLE [mBlk, 4H] dG
                 * feedback tile in L1, which caps H at ~1792. The moment that tile cannot
                 * fit L1 alongside a nominal L0B-sized B slot, go straight to the H-slabbed
                 * mode -- dG crosses through the WS plane, the cube stages [mBlk, recKC2]
                 * A chunks from there, the output h axis is split into recHS slabs (L0C /
                 * cUB / vector planes / db all [., recHS]), and W_hh streams as
                 * [recHS, recKC2] rectangles with hs*kc2 <= the L0B tile cap. */
                if (recA1 * sizeof(float) > ch::CAP_L1 - ch::CAP_L0B) {
                    const uint32_t rowsAlign = ch::CeilAlign(mBlk, ch::CUBE_BLOCK);
                    /* recHS: bounded by L0C (rowsAlign x recHS <= 64K elems) and the UB
                     * plane budget (11 planes + cUB x2 + db + xtmp + xgat + peep per slab
                     * column, minus the full-width zbuf row).
                     * ⚠⚠ recHS must be a CUBE_BLOCK (16) MULTIPLE and so must every slab
                     * tail: the AIV-side 2D strided copies state blockLen = ns*esz/32 in
                     * whole 32-byte blocks, which needs ns % 8 at fp32 and ns % 16 at fp16
                     * -- hs % 16 covers both dtypes (the Layout is dtype-blind). A bare
                     * C0F (8) ladder could stop on an 8-mod-16 width and silently
                     * truncate every fp16 slab copy. */
                    uint32_t hsCap = (ch::CAP_L0C / sizeof(float) / rowsAlign / ch::CUBE_BLOCK) *
                                     ch::CUBE_BLOCK;
                    const uint32_t ubCap =
                        (ch::CAP_UB / sizeof(float) / 2 - Max2(in, hid)) /
                        (16 * rowsMax + 12);
                    if (ubCap < hsCap) {
                        hsCap = ubCap;
                    }
                    if (hsCap > hid) {
                        hsCap = hid;
                    }
                    hsCap = hsCap / ch::CUBE_BLOCK * ch::CUBE_BLOCK;
                    /* the wedge ladder at 16 granularity (64 and 96 are both 16-multiples,
                     * so tails stay probe-relevant; the step keeps hs % 16 == 0). */
                    const auto wedged = [](uint32_t w) { return w == 64 || w == 96; };
                    while (hsCap >= ch::CUBE_BLOCK &&
                           (wedged(hsCap) || wedged(hid - (hid / hsCap) * hsCap))) {
                        hsCap -= ch::CUBE_BLOCK;
                    }
                    const uint32_t hs = hsCap;
                    if (hs == 0) {
                        return;
                    }
                    /* recKC2: L0B pair tile [hs, kc] <= 16K elems; L0A [mBlk, kc] too. */
                    uint32_t kcCap2 = (ch::CAP_L0B / sizeof(float) /
                                       ch::CeilAlign(hs, ch::CUBE_BLOCK) / C0F) * C0F;
                    const uint32_t kcA = (ch::CAP_L0A / sizeof(float) / rowsAlign / C0F) * C0F;
                    if (kcA < kcCap2) {
                        kcCap2 = kcA;
                    }
                    if (kcCap2 > hid) {
                        kcCap2 = hid;
                    }
                    const uint32_t kc2 = WedgeSafeWidth(kcCap2, hid);
                    if (kc2 == 0) {
                        return;
                    }
                    recStream = true;
                    recSlab = true;
                    recHS = hs;
                    recKC2 = kc2;
                    recKC = kc2;
                    plane = rowsMax * hs;       // the 11 vector planes are slabs now
                    recA1 = NzElems(mBlk, kc2);   // dG staging chunk, no 4H feedback tile
                    recA2 = recA1;
                    recB = NzElems(hs, kc2);
                    recC = rowsAlign * ch::CeilAlign(hs, ch::CUBE_BLOCK);
                    l1.TakeT<float>(recA1);         // the dG staging tile at offset 0 (the
                                                     // kernel hardcodes A1 offset 0)
                    recBOff[0] = l1.TakeT<float>(recB);
                    recBOff[1] = 0;
                    recBOff[2] = 0;
                    recBOff[3] = 0;
                    recL1 = l1.cur;
                } else {
                /* v1.3 streamed mode: the whole-gate [H, H] tile overflows L0B from fp32
                 * H=144 up (NzElems scales with H^2 against a 64 KB cap; H=128 sits on it
                 * exactly), so W_hh stops being L1-resident entirely and streams from GM
                 * per (timestep, gate, K-chunk) -- the TF-shaped loop, which re-reads W
                 * every step by construction. recKCIn (debug knob, 0 = auto) forces a
                 * narrower chunk -- never a wider one -- so the budget stays valid. */
                const uint32_t perBlk = ch::CeilAlign(hid, ch::CUBE_BLOCK) * C0F;
                uint32_t kcCap = (ch::CAP_L0B / sizeof(float) / perBlk) * C0F;
                if (kcCap > hid) {
                    kcCap = hid;   // hid is C0F-aligned (checked above), so this stays a whole chunk
                }
                if (kcCap == 0) {
                    return;        // H past even the narrowest streamed chunk -- refuse
                }
                /* ⚠⚠ MEASURED SILICON WEDGE (2026-09-04, B=16384 fp32, mBlk=32): a K-chunk of
                 * width 64 in the streamed recurrence wedges the cube -- the Mmad/LoadData
                 * chain at (m=32, k=64) never completes: rtStreamSynchronize times out with
                 * `aicore timeout`, no trap, all cores flagged by the watchdog. Chunk sets
                 * {96,64} and {64x4} HANG; {112,32}, {80,80,32}, {88,88} and {56x4,32} all
                 * PASS (same build, same session, interleaved runs). k=64 itself is fine on
                 * the resident path at mBlk 2 and 128 -- the wedge is the (m=32, k=64) pair.
                 * 96 is blacklisted on suspicion (it only ever appeared in a hanging
                 * sequence and was never isolated); 64 is proven. The ladder walks below any
                 * blacklisted width, checking BOTH the full chunk and the tail chunk, until
                 * neither touches the blacklist. Mirror of MmadM's m>=2 floor: an empirical
                 * silicon floor, not a formula. */
                uint32_t kc = WedgeSafeWidth(kcCap, hid);
                if (kc == 0) {
                    return;            // blacklist leaves no legal width -- refuse
                }
                if (recKCIn != 0 && recKCIn <= kcCap && recKCIn % C0F == 0) {
                    kc = recKCIn;
                }
                recStream = true;
                recSlab = false;
                recHS = 0;
                recKC2 = 0;
                recKC = kc;
                recA2 = NzElems(mBlk, kc);
                recB = NzElems(hid, kc);
                l1.TakeT<float>(recA1);             // the shared A tile at offset 0
                recBOff[0] = l1.TakeT<float>(recB);
                recBOff[1] = 0;
                recBOff[2] = 0;
                recBOff[3] = 0;
                }
            }
            recL1 = l1.cur;
        }

        /* ---- phase B -----------------------------------------------------------------------
         * dX[m, i] = sum_n dG[m, n] * w[i, n], with m = (t, r) flattened. B is `w[0:I]` read as
         * [N=I, K=4H] -- TF's own layout, no transpose materialised. K is blocked BY GATE so the
         * four B tiles for one i-chunk stay resident across the whole time loop.
         * v1.4 K-streaming: from fp32 H=1536 up the per-gate [iChunk, H] tile overflows L0B and
         * the [mX, 4H] A tile overflows L1 (both scale with H). The streamed mode reloads BOTH
         * sides per (i-chunk, t-chunk, gate, K-chunk) straight from GM -- dG column slices and w
         * column slices -- so no phase-B tile scales with H at all. The resident path is the
         * exact v1.2 code and every shape it served stays on it UNCHANGED. */
        dxC = ch::CeilAlign(mX, ch::CUBE_BLOCK) * ch::CeilAlign(iChunk, ch::CUBE_BLOCK);
        {
            const uint32_t dxBRes = NzElems(iChunk, hid);      // [N=iChunk, K=H]
            const uint32_t dxA1Res = NzElems(mX, n4);
            const uint32_t dxA2Res = NzElems(mX, hid);
            ch::Bump l1;
            if (dxBRes * sizeof(float) <= ch::CAP_L0B && dxA1Res * sizeof(float) <= ch::CAP_L1 &&
                dxA2Res * sizeof(float) <= ch::CAP_L0A) {
                dxStream = false;
                dxKC = 0;
                dxA1 = dxA1Res;
                dxA2 = dxA2Res;
                dxB = dxBRes;
                l1.TakeT<float>(dxA1);
                for (uint32_t g = 0; g < GATES; ++g) {
                    dxBOff[g] = l1.TakeT<float>(dxB);
                }
            } else {
                /* Largest C0F-multiple K chunk whose [iChunk, kc] tile fits L0B (rows padded to
                 * 16, so small iChunk wastes 2x -- that is the floor), AND whose A tile
                 * [mX, kc] fits L0A and L1 (the A side scales with mX = tcX*mBlk and is the
                 * binding wall at large mBlk). Wedge-safe by the shared ladder. One B slot,
                 * reloaded per (i0, g, kc). */
                const uint32_t iRowA = ch::CeilAlign(iChunk, ch::CUBE_BLOCK);
                const uint32_t mRowA = ch::CeilAlign(mX, ch::CUBE_BLOCK);
                uint32_t kcCap = (ch::CAP_L0B / sizeof(float) / (iRowA * C0F)) * C0F;
                const uint32_t kcA = (ch::CAP_L0A / sizeof(float) / (mRowA * C0F)) * C0F;
                if (kcA < kcCap) {
                    kcCap = kcA;
                }
                /* L1: dxA1 + dxB <= CAP_L1. NzElems(mX, kc) = kc * mRowA, so the kc bound
                 * is linear: (CAP_L1/4 - dxB) / mRowA. */
                const uint32_t kcL1 =
                    (ch::CAP_L1 / sizeof(float) - NzElems(iChunk, kcCap)) / mRowA;
                if (kcL1 < kcCap) {
                    kcCap = kcL1;
                }
                if (kcCap > hid) {
                    kcCap = hid;
                }
                const uint32_t kc = WedgeSafeWidth(kcCap, hid);
                if (kc == 0) {
                    return;
                }
                dxStream = true;
                dxKC = kc;
                dxA1 = NzElems(mX, kc);
                dxA2 = NzElems(mX, kc);
                dxB = NzElems(iChunk, kc);
                l1.TakeT<float>(dxA1);
                dxBOff[0] = l1.TakeT<float>(dxB);
                dxBOff[1] = 0;
                dxBOff[2] = 0;
                dxBOff[3] = 0;
            }
            dxL1 = l1.cur;
        }

        /* ---- phase C -----------------------------------------------------------------------
         * dW[j, n] = sum over (t, b) of xh[t,b,j] * dG[t,b,n]. A is `x` (or `h_{t-1}`) stored
         * [K=(t,b), M=j] -- the transposed side -- taken through ch::SplitAFromKM. N is one gate.
         * ⚠ K here is the FLATTENED (t, b) axis, i.e. the reduction over time happens inside the
         * cube's K loop; there is no per-timestep accumulator. */
        /* ⚠⚠ A IS READ FROM A MATERIALISED `xh^T`, NOT FROM `x`. Mmad's A operand must come from an
         * L1 tile that is the NZ image of [M, K], and both candidate matrices (xh and dG) are
         * stored [K, ...]. The mirror-image loader that would fix this -- LoadDataWithTranspose
         * into L0A -- DOES NOT EXIST on this part: it leaves L0A untouched and the Mmad multiplies
         * the previous launch's tile. Measured, see cube_helper.h. So the AIVs write xh^T once and
         * the A side is then an ordinary straight load.
         * v1.4 N-slabbing: from fp32 H=1536 up the per-gate B tile [kW, H] overflows L0B and the
         * L0C tile [jChunk, H] overflows L0C (both scale with H). The slabbed mode splits the
         * gate-N axis into dwNS slabs; the handshake round becomes per (j0, g, ns) on BOTH sides
         * (DwCube drains one slab per round, DwVector consumes one slab per round), and every
         * phase-C tile is then independent of H. The resident path is the exact v1.2 code. */
        {
            /* kRow: tile-budget width for phase C's K segments. kW <= 16 (every v1.0
             * shape) keeps kRow == kW -- bit-identical budgets to the historical corpus.
             * Larger kW walks the reduction in kRow=16-wide segments: an Mmad K above
             * CUBE_BLOCK traps on 950PR (measured: mClus=19 slab case, single kNow=19
             * round -> AICORE trap, while 16/9-wide segments on the same shapes run
             * exact, 2026-09-05). The greedy split in DwCube keeps every segment at or
             * above C0F so no sub-fractal tail is ever stranded. */
            kRow = (kW > ch::CUBE_BLOCK) ? ch::CUBE_BLOCK : kW;
            const uint32_t dwB2Res = TransElems(kRow, hid);
            const uint32_t dwCRes = ch::CeilAlign(jChunk, ch::CUBE_BLOCK) *
                                    ch::CeilAlign(hid, ch::CUBE_BLOCK);
            const uint32_t dwB1Res = NzElems(kRow, hid);
            const uint32_t dwARes = NzElems(jChunk, kRow);   // [M=jChunk, K=kRow], L0A == L1 copy
            if (dwB2Res * sizeof(float) <= ch::CAP_L0B && dwCRes * sizeof(float) <= ch::CAP_L0C &&
                dwB1Res * sizeof(float) <= ch::CAP_L1 &&
                dwARes * sizeof(float) <= ch::CAP_L0A) {
                dwSlab = false;
                dwNS = 0;
                dwA1 = NzElems(jChunk, kRow);     // [M=jChunk, K=kRow]
                dwA2 = NzElems(jChunk, kRow);
                dwB1 = dwB1Res;                  // [K=kRow, N=H]
                dwB2 = dwB2Res;
                dwC = dwCRes;
                ch::Bump l1;
                l1.TakeT<float>(dwA1);
                dwBOff = l1.TakeT<float>(dwB1);
                dwL1 = l1.cur;
            } else {
                /* Largest C0F-multiple N slab whose [kW, ns] tiles fit BOTH L0B (transposing
                 * load, whole fractals) and L0C (with the jChunk the picker handed us), and
                 * whose L1 tile fits. Wedge-safe by the shared ladder. */
                const uint32_t kWa = ch::CeilAlign(kW, ch::CUBE_BLOCK);
                const uint32_t jCa = ch::CeilAlign(jChunk, ch::CUBE_BLOCK);
                uint32_t nsCap = (ch::CAP_L0B / sizeof(float) / kWa / ch::CUBE_BLOCK) *
                                 ch::CUBE_BLOCK;
                const uint32_t nsC = (ch::CAP_L0C / sizeof(float) / jCa / ch::CUBE_BLOCK) *
                                     ch::CUBE_BLOCK;
                if (nsC < nsCap) {
                    nsCap = nsC;
                }
                const uint32_t nsL1 = (ch::CAP_L1 / sizeof(float) / kWa / C0F) * C0F;
                if (nsL1 < nsCap) {
                    nsCap = nsL1;
                }
                if (nsCap > hid) {
                    nsCap = hid;
                }
                const uint32_t ns = WedgeSafeWidth(nsCap, hid);
                if (ns == 0) {
                    return;
                }
                dwSlab = true;
                dwNS = ns;
                if (NzElems(jChunk, kRow) * sizeof(float) > ch::CAP_L0A) {
                    return;   // the A tile's L0A copy has no slab lever (M=jChunk, K=kRow)
                }
                dwA1 = NzElems(jChunk, kRow);
                dwA2 = NzElems(jChunk, kRow);
                dwB1 = NzElems(kRow, ns);         // [K=kRow, N=ns]
                dwB2 = TransElems(kRow, ns);
                dwC = jCa * ch::CeilAlign(ns, ch::CUBE_BLOCK);
                ch::Bump l1;
                l1.TakeT<float>(dwA1);
                dwBOff = l1.TakeT<float>(dwB1);
                dwL1 = l1.cur;
            }
        }

        /* ---- UB ----------------------------------------------------------------------------
         * ⚠⚠ VECOUT AND VECCALC ARE THE SAME PHYSICAL BUFFER. A `LocalTensor<float>(VECOUT, 0, n)`
         * and a `LocalTensor<float>(VECCALC, 0, n)` are the SAME BYTES -- the two positions say what
         * a tensor is FOR, not where it lives. So the Fixpipe drain destination has to be allocated
         * out of this one bump like everything else. It was not, and phase A's drain (at 0) then sat
         * on top of the bias accumulator (also at 0): every step overwrote db with dh, and `b_grad`
         * came back wrong while every other output was exact. */
        ch::Bump ub;
        /* v1.5: in slab mode every phase-A UB region is [., recHS]-sized; nothing on the
         * AIV side scales with H any more (the full-H WS planes carry the state). */
        const uint32_t paW = recSlab ? recHS : hid;
        /* v1.5: the slab drain is DOUBLE-BUFFERED ([2][rowsMax, recHS]) -- the cube may be
         * one slab ahead of the AIV consumption without a back-pressure round. */
        recCub = ub.TakeT<float>(rowsMax * paW * (recSlab ? 2 : 1));
        /* v1.5.2 split-K sizing: grows the region by (recSplit-1) more units. The split
         * turns the recurrence GEMM's single sequential-K L0C chain into S segment chains
         * drained separately (the AIV tree-adds them), cutting the rounding depth that
         * dominated dx/dh_prev noise on small shapes (measured 2026-09-08, f_062/f_183).
         * Slab mode keeps the v1.5 banking untouched. */
        recSplit = 1;
        if (!recSlab) {
            uint32_t cap = 16;   // v1.5.2: fine flat-K segments for both resident and streamed
            const uint32_t kTot = GATES * hid;
            cap = (cap < kTot / C0F) ? cap : (kTot / C0F);        // every segment >= one fractal width
            const uint32_t unit = rowsMax * paW;    // elements per segment
            /* The bump is linear, so growing this region by E shifts every later offset
             * (and ubBase) by E; the S=1 totals stay valid predictors. Constraint: the
             * grown ubA total must stay under CAP_UB -- rest = every TakeT after this
             * one in the `ub` bump, at S=1: db + zbuf + xtmp + xgat + 11 planes + 6 peep. */
            const uint32_t rest = (recSlab ? GATES * recHS : n4) + Max2(in, hid) +
                                  rowsMax * Max2(in, paW) + rowsMax + plane * 11 + paW * 6;
            const uint32_t usedBytes = ub.cur + rest * (uint32_t)sizeof(float);  // ubA @ S=1
            uint32_t slackElems =
                (ch::CAP_UB > usedBytes) ? ((ch::CAP_UB - usedBytes) / (uint32_t)sizeof(float)) : 0;
            while (cap > 1 && (cap - 1) * unit > slackElems) { cap /= 2; }
            /* v1.5.2 fix: the segment walk uses segW = CeilAlign(CeilDiv(kTot, cap), C0F),
             * whose ACTUAL segment count is ceil(kTot / segW) -- smaller than cap whenever
             * the alignment rounds up (measured: kTot=516/cap=16 -> segW=40 -> 13 segments,
             * and the AIV folded all 16, summing 3 never-written UB regions -- o2 off by
             * garbage). Store the ACTUAL count so cube and AIV agree by construction. */
            if (cap > 1) {
                const uint32_t segW = ch::CeilAlign(ch::CeilDiv(kTot, cap), C0F);
                recSplit = ch::CeilDiv(kTot, segW);
            } else {
                recSplit = 1;
            }
            if (recSplit > 1) {
                /* Advance the bump ONLY -- recCub must keep the REGION START. Assigning
                 * the extension TakeT's return shifted the whole tensor one unit late and
                 * the last segment's drain landed past the region into dbAcc (measured
                 * 2026-09-08: f_062 db's i/f/c slots clobbered, o slot exact). */
                (void)ub.TakeT<float>(unit * (recSplit - 1));
            }
        }
        dxSplit = 1;
        db = ub.TakeT<float>(recSlab ? GATES * recHS : n4);   // ⚠ below every phase's scratch
        zbuf = ub.TakeT<float>(Max2(in, hid));   // a row of zeros, for the x_grad tail
        xtmp = ub.TakeT<float>(rowsMax * Max2(in, paW));
        xgat = ub.TakeT<float>(rowsMax);
        const uint32_t ubBase = ub.cur;

        dh = ub.TakeT<float>(plane);
        dc = ub.TakeT<float>(plane);
        cprev = ub.TakeT<float>(plane);
        gi = ub.TakeT<float>(plane);
        gf = ub.TakeT<float>(plane);
        gg = ub.TakeT<float>(plane);
        go = ub.TakeT<float>(plane);
        gco = ub.TakeT<float>(plane);
        t1 = ub.TakeT<float>(plane);
        t2 = ub.TakeT<float>(plane);
        t3 = ub.TakeT<float>(plane);
        dwci = ub.TakeT<float>(paW);
        dwcf = ub.TakeT<float>(paW);
        dwco = ub.TakeT<float>(paW);
        wciUB = ub.TakeT<float>(paW);
        wcfUB = ub.TakeT<float>(paW);
        wcoUB = ub.TakeT<float>(paW);
        const uint32_t ubA = ub.cur;

        ch::Bump ubb(ubBase);
        dxCub = ubb.TakeT<float>(rowsMaxX * iChunk);
        /* v1.5.2 split-K sizing for the dX GEMM (dxSplit): same discipline as recSplit.
         * The ubb bump holds only this region, so S segments fit while the grown base
         * stays under CAP_UB; cap 16 keeps every segment >= one fractal of the 4H K. */
        {
            /* resident dX holds all four B tiles in L1 (no K-offset reload), so its split
             * granularity is the gate; the streamed path reloads B per chunk and can go
             * as fine as one fractal per segment. */
            const uint32_t capIn = 16;
            uint32_t cap = (capIn < (GATES * hid) / C0F) ? capIn : ((GATES * hid) / C0F);
            const uint32_t dxUnitB = ch::CeilAlign(rowsMaxX * iChunk * (uint32_t)sizeof(float),
                                                   ch::C0_BYTES);
            while (cap > 1 && ubBase + (size_t)cap * dxUnitB > ch::CAP_UB) { cap /= 2; }
            /* v1.5.2 fix: same actual-count discipline as recSplit (see above). */
            if (cap > 1) {
                const uint32_t kTotD = GATES * hid;
                const uint32_t segWD = ch::CeilAlign(ch::CeilDiv(kTotD, cap), C0F);
                dxSplit = ch::CeilDiv(kTotD, segWD);
            } else {
                dxSplit = 1;
            }
            if (dxSplit > 1) {
                (void)ubb.TakeT<float>(rowsMaxX * iChunk * (dxSplit - 1));   // same: bump only
            }
        }
        ch::Bump ubc(ubBase);
        dwCub = ubc.TakeT<float>(ch::CeilDiv(jChunk, 2) * (dwSlab ? dwNS : hid));

        ubBytes = Max2(ubA, Max2(ubb.cur, ubc.cur));
        l1Bytes = Max2(recL1, Max2(dxL1, dwL1));
        l0aBytes = Max2(recA2, Max2(dxA2, dwA2)) * sizeof(float);
        l0bBytes = Max2(recB, Max2(dxB, dwB2)) * sizeof(float);
        l0cBytes = Max2(recC, Max2(dxC, dwC)) * sizeof(float);

        ok = l1Bytes <= ch::CAP_L1 && l0aBytes <= ch::CAP_L0A && l0bBytes <= ch::CAP_L0B &&
             l0cBytes <= ch::CAP_L0C && ubBytes <= ch::CAP_UB;
    }
};

}   // namespace blg

/*!
 * \file block_lstm_grad_tiling.h
 * \brief TilingData for unified BlockLSTMGrad (V1+V2) -- fp32, Ascend 950PR.
 */
#include <cstdint>

struct BlockLstmGradTilingData {
    uint32_t batch;        // B
    uint32_t inputSize;    // I (REAL, as the API contract states)
    uint32_t hiddenSize;   // H (REAL)
    uint32_t padI;         // I rounded up to the dtype's C0 -- every on-chip extent's unit
    uint32_t padH;         // H rounded up to the dtype's C0
    uint32_t isFp16;       // 1 = fp16 operands, 0 = fp32: the kernel entry's template selector
    uint32_t timeStep;     // T
    uint32_t seqLenMax;    // <= T

    uint32_t rowsPerBlock; // mBlk
    uint32_t blockDim;     // B / rowsPerBlock

    uint32_t tChunkX;
    uint32_t iChunk;
    uint32_t tChunkW;
    uint32_t jChunk;
    uint32_t reduceMode;

    uint32_t usePeephole;  // 0 or 1
    uint32_t gateOrder;    // 0=IFCO (V2), 1=ICFO (V1)

    // Padded restage copies of the REAL-H/I user inputs (phase 0 writes these; see
    // block_lstm_grad.cpp). All extents padded; tails zero-filled. The kernels read
    // ONLY these, never the user tensors, so no load can cross a tensor end.
    uint64_t offPadX;      // [T, B, padI]
    uint64_t offPadW;      // [padI+padH, 4*padH]
    uint64_t offPadPeep;   // [3, padH]            wci/wcf/wco
    uint64_t offPadGates;  // [7, T, B, padH]      i, f, o, ci, co, h, cs (internal order)
    uint64_t offPadCsG;    // [T, B, padH]         cs_grad
    uint64_t offPadHG;     // [T, B, padH]         h_grad
    uint64_t offPadCsP;    // [B, padH]            cs_prev
    uint64_t offPadHp;     // [B, padH]            h_prev

    uint64_t offDg;        // [T, B, 4*padH]
    uint64_t offXhT;       // [blockDim, padI+padH, T*rowsPerBlock]
    uint64_t offWPar;      // [blockDim, padI+padH, 4*padH] w_grad partials per cluster
    uint64_t offBPar;      // [blockDim, 4*padH] b_grad partials per cluster
    uint64_t offPeepPar;   // [blockDim, 3*padH] peephole grad partials per cluster
    uint64_t offXG;        // [T, B, padI]    x_grad padded staging (odd-shape scatter src)
    uint64_t offCspG;      // [B, padH]       cs_prev_grad padded staging
    uint64_t offHpG;       // [B, padH]       h_prev_grad padded staging
    uint64_t offWRed;      // [padI+padH, 4*padH] reduced w_grad padded staging

    // ---- v1.1 wave tiling (mirror of the forward's): decouples B/I/H from whole-
    // operand on-chip residency. 0/identity means "v1.0 loops" and the entry
    // dispatches to the original phases. See block_lstm_tiling.h for the full
    // rationale; the grad phases that consume these fields are the RecCube/RecVector
    // row-chunking (tiledB) and the dX/dW A-tile K-streaming (tiledA fields are
    // reserved for the dX wave; the dW phase tiles K by tChunkW already). */
    uint32_t tiledA;       // 1 = dX phase runs the wave path (M waves x K stream)
    uint32_t mWaveA;       // dX: batch rows per wave (one timestep per wave)
    uint32_t kTileA;       // dX: K block width (c0-mult; tail block exact-k)
    uint32_t nTileA;       // dX: N slab width (c0-mult; tail slab exact-n)
    uint32_t xDirect;      // 1 = padI == I: restage skipped, user x read directly
    uint32_t wDirect;      // 1 = padI == I && padH == H: padW skipped, user w read directly
    uint32_t bDirect;      // reserved (grad has no bias-table seeding)
    uint32_t tiledB;       // 1 = reverse recurrence runs in row chunks (large B)
    uint32_t rowChunkB;    // recurrence: batch rows per chunk
    uint32_t hSlabB;       // reserved (grad recurrence keeps full-width planes)
    uint32_t kTileB;       // reserved
    /* RUNTIME phase ablation (chunked-corruption bisection): 0 = all phases (default),
     * 1 = Rec only, 2 = Dx only, 3 = Dw only, 7 = Rec+Dx, 8 = Rec+Dw. Set via env
     * BLG_DBG_PHASE on the host; the kernel loops dispatch on this instead of the
     * compile-time macro so one build serves every ablation. */
    uint32_t dbgPhase;
};

#endif  // BLOCK_LSTM_GRAD_TILING_H
