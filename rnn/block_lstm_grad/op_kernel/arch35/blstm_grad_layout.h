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
#ifndef BLSTM_GRAD_LAYOUT_H
#define BLSTM_GRAD_LAYOUT_H

#include "onchip_budget.h"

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

struct Layout {
    uint32_t b, in, hid, steps, seqMax;
    uint32_t mAll;                       // FULL batch -- the GM row stride
    uint32_t mBlk, rowsMax, plane;       // one cluster's rows; one AIV's share of them
    uint32_t n4;                         // 4H, the gate-minor width

    /* ---- phase A: the recurrence ---- */
    uint32_t recA1, recA2, recB, recC;   // element counts
    uint32_t recBOff[GATES], recL1;

    /* ---- phase B: dX ---- */
    uint32_t tcX, iChunk, mX, rowsMaxX;
    uint32_t dxA1, dxA2, dxB, dxC;
    uint32_t dxBOff[GATES], dxL1;

    /* ---- phase C: dW ---- */
    uint32_t tcW, jChunk, kW;
    uint32_t kTot;                       // T*mBlk -- the flattened (t, b) extent ONE cluster owns,
                                         // i.e. the row pitch of its xh^T slice
    /* ⚠ dwB1 (the L1 tile) and dwB2 (the L0B tile) are DIFFERENT NUMBERS. Phase C's B side goes
     * through the TRANSPOSING load, which fills whole 16x16 fractals in both directions while the
     * NZ tile it reads is c0-granular in K. They coincide whenever H is a multiple of 16, which is
     * every shape we run -- so conflating them would be correct here and silently short at the
     * first H that is 8 mod 16. */
    uint32_t dwA1, dwA2, dwB1, dwB2, dwC;
    uint32_t dwBOff, dwL1;

    /* ---- UB ---- */
    uint32_t recCub;                     // phase A's drain destination [rowsMax, H]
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
                   uint32_t jChunkIn)
        : b(bIn), in(iIn), hid(hIn), steps(tIn), seqMax(smIn), mAll(bIn), mBlk(mBlkIn),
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
        if (in % C0F != 0 || hid % C0F != 0 || b % mBlk != 0) {
            return;
        }
        rowsMax = SPLIT ? ch::CeilDiv(mBlk, 2) : mBlk;
        plane = rowsMax * hid;
        mX = tcX * mBlk;
        rowsMaxX = SPLIT ? ch::CeilDiv(mX, 2) : mX;
        kW = tcW * mBlk;
        kTot = steps * mBlk;

        /* ---- phase A -----------------------------------------------------------------------
         * Per gate: A = dG_t[:, gH:(g+1)H] (a column block of the shared [mBlk, 4H] L1 tile the
         * AIVs feed back), B = w[I:][:, gH:(g+1)H] read as [N=H, K=H]. Four Mmads accumulate the
         * four gates into ONE L0C tile, exactly as the torch-side backward already does. */
        recA1 = NzElems(mBlk, n4);
        recA2 = NzElems(mBlk, hid);
        recB = NzElems(hid, hid);        // [N=H, K=H]; same footprint either way at H x H
        recC = ch::CeilAlign(mBlk, ch::CUBE_BLOCK) * ch::CeilAlign(hid, ch::CUBE_BLOCK);
        {
            ch::Bump l1;
            l1.TakeT<float>(recA1);                       // the shared A tile at offset 0
            for (uint32_t g = 0; g < GATES; ++g) {
                recBOff[g] = l1.TakeT<float>(recB);       // W_hh, gate by gate, RESIDENT
            }
            recL1 = l1.cur;
        }

        /* ---- phase B -----------------------------------------------------------------------
         * dX[m, i] = sum_n dG[m, n] * w[i, n], with m = (t, r) flattened. B is `w[0:I]` read as
         * [N=I, K=4H] -- TF's own layout, no transpose materialised. K is blocked BY GATE so the
         * four B tiles for one i-chunk stay resident across the whole time loop. */
        dxA1 = NzElems(mX, n4);
        dxA2 = NzElems(mX, hid);
        dxB = NzElems(iChunk, hid);      // [N=iChunk, K=H]
        dxC = ch::CeilAlign(mX, ch::CUBE_BLOCK) * ch::CeilAlign(iChunk, ch::CUBE_BLOCK);
        {
            ch::Bump l1;
            l1.TakeT<float>(dxA1);
            for (uint32_t g = 0; g < GATES; ++g) {
                dxBOff[g] = l1.TakeT<float>(dxB);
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
         * the A side is then an ordinary straight load. */
        dwA1 = NzElems(jChunk, kW);      // [M=jChunk, K=kW]
        dwA2 = NzElems(jChunk, kW);
        dwB1 = NzElems(kW, hid);         // [K=kW, N=H]
        dwB2 = TransElems(kW, hid);
        dwC = ch::CeilAlign(jChunk, ch::CUBE_BLOCK) * ch::CeilAlign(hid, ch::CUBE_BLOCK);
        {
            ch::Bump l1;
            l1.TakeT<float>(dwA1);
            dwBOff = l1.TakeT<float>(dwB1);
            dwL1 = l1.cur;
        }

        /* ---- UB ----------------------------------------------------------------------------
         * ⚠⚠ VECOUT AND VECCALC ARE THE SAME PHYSICAL BUFFER. A `LocalTensor<float>(VECOUT, 0, n)`
         * and a `LocalTensor<float>(VECCALC, 0, n)` are the SAME BYTES -- the two positions say what
         * a tensor is FOR, not where it lives. So the Fixpipe drain destination has to be allocated
         * out of this one bump like everything else. It was not, and phase A's drain (at 0) then sat
         * on top of the bias accumulator (also at 0): every step overwrote db with dh, and `b_grad`
         * came back wrong while every other output was exact. */
        ch::Bump ub;
        recCub = ub.TakeT<float>(rowsMax * hid);   // phase A's drain -- dh for the earlier step
        db = ub.TakeT<float>(n4);        // ⚠ below every phase's scratch: it outlives all of them
        zbuf = ub.TakeT<float>(Max2(in, hid));   // a row of zeros, for the x_grad tail
        xtmp = ub.TakeT<float>(rowsMax * Max2(in, hid));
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
        dwci = ub.TakeT<float>(hid);
        dwcf = ub.TakeT<float>(hid);
        dwco = ub.TakeT<float>(hid);
        wciUB = ub.TakeT<float>(hid);
        wcfUB = ub.TakeT<float>(hid);
        wcoUB = ub.TakeT<float>(hid);
        const uint32_t ubA = ub.cur;

        ch::Bump ubb(ubBase);
        dxCub = ubb.TakeT<float>(rowsMaxX * iChunk);
        ch::Bump ubc(ubBase);
        dwCub = ubc.TakeT<float>(ch::CeilDiv(jChunk, 2) * hid);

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

#endif   // BLSTM_GRAD_LAYOUT_H
