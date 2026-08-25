/* blstm_grad_impl.h -- the three phases of BlockLstmGradV2, device side.
 *
 *   A  reverse recurrence     dG[t] per step; the dh / dcs carries; db accumulated in UB
 *   B  dX = dG @ w[0:I]^T     per-row, no reduction
 *   C  dW += xh^T @ dG        ⚠ the ONE cross-cluster reduction -- GM atomic add
 *
 * ⚠⚠ ALL THREE ARE PARTITIONED ON BATCH ROWS, so there is no grid barrier anywhere. Phase A's
 * recurrence is per-row by construction; phase B's `dX[t,b,:]` depends only on `dG[t,b,:]`; phase C
 * reduces over (t, b) and therefore DOES cross clusters -- which is why it, and only it, ends in an
 * atomic add rather than a plain store.
 *
 * ⚠ THE OPERATOR IS NOT DETERMINISTIC AND MUST NOT BE CALLED SO. Atomic add fixes no summation
 * order, so dW and db move in their last bits run to run (measured ~1.9e-06 absolute / 3.6e-07
 * relative, i.e. the same order as fp32 reduction itself). Floating-point addition is not
 * associative; this is normal. What would be wrong is a caller building an equivalence check on a
 * determinism claim we never made.
 *
 * ⚠⚠ w_grad AND b_grad MUST BE ZERO ON ENTRY. They are accumulated into, not written. The host
 * allocates them zeroed; a kernel-side zeroing pass would need a grid barrier between the zeroing
 * and the first atomic, which is exactly the thing this design does not have.
 *
 * THE HANDSHAKE IS ONE SHAPE, USED IN ALL THREE PHASES
 *   AIC   CubeWaitVec  -> compute -> drain L0C->UB -> CubeSignalVec
 *   AIV   (prepare)    -> VecSignalCube -> VecWaitCube -> consume UB
 * ⚠ V2C is a BARRIER, not a counter: BOTH AIVs must set and the cube consumes the round exactly
 * once. A subcore that owns no rows still has to ride every round or its partner stalls.
 *
 * Compile with -DENABLE_CV_COMM_VIA_SSBUF=1 -D__MIX_CORE_AIC_RATION__=2. They assert AIC:AIV == 2,
 * i.e. they are part of BEING a __mix__(1,2) kernel, not a tuning knob.
 */
#ifndef BLSTM_GRAD_IMPL_H
#define BLSTM_GRAD_IMPL_H

#include "kernel_operator.h"
#include "cube_helper.h"
#include "vec_helper.h"
#include "sync_helper.h"
#include "blstm_grad_layout.h"
#include "block_lstm_grad_tiling.h"

namespace blg {

/* One [rows, H] plane of a gate-minor [rows, 4H] block in GM. Same pair as the torch-side backward
 * uses; a strided DataCopy rather than a contiguous load plus a gather, because the interleaved
 * staging buffer would cost four planes in and four out and the UB budget has no room for eight. */
__aicore__ inline void StoreGatePlane(const AscendC::GlobalTensor<float>& gm,
                                      const AscendC::LocalTensor<float>& src, uint32_t rows,
                                      uint32_t hid, uint32_t g)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = (uint16_t)rows;
    cp.blockLen = (uint16_t)(hid * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = 0;
    cp.dstStride = (uint16_t)((GATES * hid - hid) * sizeof(float) / AscendC::ONE_BLK_SIZE);
    AscendC::DataCopy(gm[g * hid], src, cp);
}

/* The shared L1 A-tile of phase A: [mBlk, 4H] NZ, gate g owning column blocks [gH/c0, (g+1)H/c0).
 * ⚠ H must be a multiple of c0 or two gates share a column block and their writers collide. */
__aicore__ inline ch::NzLayout RecATile(const Layout& L)
{
    return ch::NzLayout(L.mBlk, L.n4, C0F, L.mBlk);
}
/* ⚠ Parameterised by the CHUNK's row count, not the allocation's: see the note at phase C's
 * SplitA. mNow < mX whenever tChunkX does not divide seqLenMax, and the mismatch is silent. */
__aicore__ inline ch::NzLayout DxATile(uint32_t mNow, const Layout& L)
{
    return ch::NzLayout(mNow, L.n4, C0F, mNow);
}

/* =============================================================================================
 * Phase A -- the reverse recurrence.
 * =========================================================================================== */

/* ⚠ B IS TF's OWN `w[I:]`, READ AS [N=H, K=H] PER GATE -- NOT a transposed copy of it.
 * The recurrence needs `dh[b,h] = sum_n dG[b,n] * w[I+h, n]`, whose B operand is the TRANSPOSE of
 * the [H, 4H] block TF hands us. `ch::SplitBFromNK` takes that transpose inside the L1 -> L0B move,
 * so `w` is read where it lies and no workspace copy exists to go stale. */
__aicore__ inline void RecCube(AscendC::GlobalTensor<float> wGM, AscendC::LocalTensor<float> cUB,
                               const Layout& L, uint32_t gateOrder)
{
    (void)gateOrder;
    AscendC::LocalTensor<float> a1(AscendC::TPosition::A1, 0, L.recA1);
    AscendC::LocalTensor<float> a2(AscendC::TPosition::A2, 0, L.recA2);
    AscendC::LocalTensor<float> b2(AscendC::TPosition::B2, 0, L.recB);
    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, 0, L.recC);
    const ch::NzLayout aLay = RecATile(L);
    const uint32_t wHhBase = L.in * L.n4;

    // dG is stored in our internal order [i, f, g, o].
    // w's columns follow gate_order: IFCO=[i,f,g,o] (identity), ICFO=[i,g,f,o] (swap 1,2).
    // So when reading w's column for gate g, map to w's physical column:
    uint32_t gCol[4] = {0, 1, 2, 3};
    if (gateOrder == 1) { gCol[0] = 0; gCol[1] = 2; gCol[2] = 1; gCol[3] = 3; }

    for (uint32_t g = 0; g < GATES; ++g) {
        AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.recBOff[g], L.recB);
        ch::CopyInNd2Nz<float>(b1, wGM[wHhBase + gCol[g] * L.hid], L.hid, L.hid, L.n4, L.hid);
    }
    sh::WaitMte2ToMte1();

    for (uint32_t s = 0; s < L.seqMax; ++s) {
        sh::CubeWaitVec();   // dG_t has landed in L1 (and the AIVs are done reading cUB)
        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.recBOff[g], L.recB);
            ch::SplitA<float>(a2, a1[aLay.ColBlock(g * L.hid / C0F)], L.mBlk, L.hid);
            ch::SplitBFromNK<float>(b2, b1, L.hid, L.hid);
            sh::WaitMte1ToM();
            if (g == 0) {
                ch::MmadPlain(c, a2, b2, L.mBlk, L.hid, L.hid);
            } else {
                ch::MmadAccum(c, a2, b2, L.mBlk, L.hid, L.hid);
            }
            /* The next gate reuses L0A/L0B, so its MTE1 loads must not overtake this Mmad's reads.
             * Without this the last gate silently wins parts of the earlier ones. */
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        sh::WaitMToFix();
        ch::DrainToUB(cUB, c, L.mBlk, L.hid, SPLIT);
        sh::CubeSignalVec();
    }
}

/* The equations, upstream's numbering (lstm_ops.h, BlockLSTMBprop::operator()):
 *   (B1) do  = o*(1-o)*dh*co               (B2) dcs = (1-co*co)*dh*o + dcs_in
 *   (B4) dci = (1-ci*ci)*dcs*i             (B5) df  = f*(1-f)*dcs*cs_prev
 *   (B6) di  = i*(1-i)*dcs*ci              (B8) dcs_carry = dcs*f
 *   (B14) b_grad += sum over t and b of dgates
 *
 * ⚠ NO cell_clip DERIVATIVE, AND THAT IS CORRECT. Upstream's grad op reads only `use_peephole`; the
 * forward clip is treated as an identity and gradients flow unattenuated where cs saturated. That
 * is an inconsistency in TF itself, and reproducing it is the point -- do not "complete" it.
 *
 * ⚠ dh AND dcs ARE SEEDED AT ZERO, NOT FROM THE LAST STEP'S GRADIENT. TF adds the external
 * gradient INSIDE the loop every step (`dh = carry + h_grad[t]`); the final step is not a special
 * case. Seeding from `h_grad[T-1]` instead would double-count it.
 */
__aicore__ inline void RecVector(AscendC::LocalTensor<float> cUB, const ch::RowStripe& stripe,
                                 uint32_t blockBase, AscendC::GlobalTensor<float> fiGM,
                                 AscendC::GlobalTensor<float> fcsGM, AscendC::GlobalTensor<float> ffGM,
                                 AscendC::GlobalTensor<float> foGM, AscendC::GlobalTensor<float> fciGM,
                                 AscendC::GlobalTensor<float> fcoGM, AscendC::GlobalTensor<float> csPrevGM,
                                 AscendC::GlobalTensor<float> csGradGM, AscendC::GlobalTensor<float> hGradGM,
                                 AscendC::GlobalTensor<float> dgGM, AscendC::GlobalTensor<float> oCspGM,
                                 AscendC::GlobalTensor<float> oHpGM, const Layout& L,
                                 AscendC::GlobalTensor<float> wciGM, AscendC::GlobalTensor<float> wcfGM,
                                 AscendC::GlobalTensor<float> wcoGM,
                                 AscendC::GlobalTensor<float> oWciG, AscendC::GlobalTensor<float> oWcfG,
                                 AscendC::GlobalTensor<float> oWcoG,
                                 uint32_t usePeephole, uint32_t gateOrder)
{
    AscendC::LocalTensor<float> dbAcc(AscendC::TPosition::VECCALC, L.db, L.n4);
    AscendC::LocalTensor<float> dh(AscendC::TPosition::VECCALC, L.dh, L.plane);
    AscendC::LocalTensor<float> dc(AscendC::TPosition::VECCALC, L.dc, L.plane);
    AscendC::LocalTensor<float> cprev(AscendC::TPosition::VECCALC, L.cprev, L.plane);
    AscendC::LocalTensor<float> gi(AscendC::TPosition::VECCALC, L.gi, L.plane);
    AscendC::LocalTensor<float> gf(AscendC::TPosition::VECCALC, L.gf, L.plane);
    AscendC::LocalTensor<float> gg(AscendC::TPosition::VECCALC, L.gg, L.plane);
    AscendC::LocalTensor<float> go(AscendC::TPosition::VECCALC, L.go, L.plane);
    AscendC::LocalTensor<float> gco(AscendC::TPosition::VECCALC, L.gco, L.plane);
    AscendC::LocalTensor<float> t1(AscendC::TPosition::VECCALC, L.t1, L.plane);
    AscendC::LocalTensor<float> t2(AscendC::TPosition::VECCALC, L.t2, L.plane);
    AscendC::LocalTensor<float> t3(AscendC::TPosition::VECCALC, L.t3, L.plane);
    AscendC::LocalTensor<float> dwciAcc(AscendC::TPosition::VECCALC, L.dwci, L.hid);
    AscendC::LocalTensor<float> dwcfAcc(AscendC::TPosition::VECCALC, L.dwcf, L.hid);
    AscendC::LocalTensor<float> dwcoAcc(AscendC::TPosition::VECCALC, L.dwco, L.hid);
    AscendC::LocalTensor<float> wciUB(AscendC::TPosition::VECCALC, L.wciUB, L.hid);
    AscendC::LocalTensor<float> wcfUB(AscendC::TPosition::VECCALC, L.wcfUB, L.hid);
    AscendC::LocalTensor<float> wcoUB(AscendC::TPosition::VECCALC, L.wcoUB, L.hid);
    AscendC::LocalTensor<float> a1(AscendC::TPosition::A1, 0, L.recA1);

    const uint32_t work = stripe.count * L.hid;
    const uint32_t gRow = blockBase + stripe.base;
    const ch::NzLayout aLay = RecATile(L);

    if (stripe.count == 0) {
        for (uint32_t s = 0; s < L.seqMax; ++s) {
            sh::VecSignalCube();
            sh::VecWaitCube();
        }
        return;
    }

    AscendC::Duplicate(dh, 0.0f, work);
    AscendC::Duplicate(dc, 0.0f, work);
    if (usePeephole) {
        AscendC::DataCopy(wciUB, wciGM, L.hid);
        AscendC::DataCopy(wcfUB, wcfGM, L.hid);
        AscendC::DataCopy(wcoUB, wcoGM, L.hid);
        AscendC::Duplicate(dwciAcc, 0.0f, L.hid);
        AscendC::Duplicate(dwcfAcc, 0.0f, L.hid);
        AscendC::Duplicate(dwcoAcc, 0.0f, L.hid);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint32_t s = 0; s < L.seqMax; ++s) {
        const uint32_t t = L.seqMax - 1 - s;                     // REVERSE sweep
        const uint32_t gOff = (t * L.mAll + gRow) * L.hid;
        const uint32_t sOff = (t * L.mAll + gRow) * GATES * L.hid;

        AscendC::DataCopy(gi, fiGM[gOff], work);
        AscendC::DataCopy(gf, ffGM[gOff], work);
        AscendC::DataCopy(gg, fciGM[gOff], work);
        AscendC::DataCopy(go, foGM[gOff], work);
        AscendC::DataCopy(gco, fcoGM[gOff], work);
        /* cs_{t-1}: the `cs_prev` input at t == 0, the saved `cs` plane afterwards. */
        if (t == 0) {
            AscendC::DataCopy(cprev, csPrevGM[gRow * L.hid], work);
        } else {
            AscendC::DataCopy(cprev, fcsGM[((t - 1) * L.mAll + gRow) * L.hid], work);
        }
        AscendC::DataCopy(t1, hGradGM[gOff], work);
        AscendC::DataCopy(t2, csGradGM[gOff], work);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Add(dh, dh, t1, work);                          // dh   = carry + h_grad[t]
        AscendC::Add(dc, dc, t2, work);                          // dcs  = carry + cs_grad[t]
        AscendC::PipeBarrier<PIPE_ALL>();

        /* (B2) dcs += (1 - co^2) * dh * o.  ⚠ BEFORE `go` is overwritten by (B1). */
        AscendC::Mul(t1, gco, gco, work);
        AscendC::Muls(t1, t1, -1.0f, work);
        AscendC::Adds(t1, t1, 1.0f, work);
        AscendC::Mul(t1, t1, go, work);
        AscendC::Mul(t1, t1, dh, work);
        AscendC::Add(dc, dc, t1, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        /* (B1) dO = dh * co * o * (1-o) -> `go`, whose o is dead afterwards. */
        AscendC::Mul(t1, dh, gco, work);
        AscendC::Muls(t2, go, -1.0f, work);
        AscendC::Adds(t2, t2, 1.0f, work);
        AscendC::Mul(t2, t2, go, work);
        AscendC::Mul(go, t1, t2, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        /* Peephole feedback from output gate: dcs += wco*do.
         * MUST come before B4/B6 (chain rule: do depends on c_t).
         * Broadcast wco to full plane via t1 (dead after B1, B4 will overwrite).
         * ⚠ Do NOT use gg — it holds ci values needed by B4/B6. */
        if (usePeephole) {
            for (uint32_t r = 0; r < stripe.count; ++r) {
                AscendC::DataCopy(t1[r * L.hid], wcoUB, L.hid);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Mul(gco, t1, go, work);
            AscendC::Add(dc, dc, gco, work);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        /* (B4) dci -> t1  and  (B6) di -> t2. ⚠ Both read i AND ci, so neither may be written in
         * place -- which is why these two need temporaries while dO and df do not. */
        AscendC::Mul(t1, gg, gg, work);
        AscendC::Muls(t1, t1, -1.0f, work);
        AscendC::Adds(t1, t1, 1.0f, work);
        AscendC::Mul(t1, t1, gi, work);
        AscendC::Mul(t1, t1, dc, work);
        AscendC::Muls(t2, gi, -1.0f, work);
        AscendC::Adds(t2, t2, 1.0f, work);
        AscendC::Mul(t2, t2, gi, work);
        AscendC::Mul(t2, t2, gg, work);
        AscendC::Mul(t2, t2, dc, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        /* (B5) df -> t3, then (B8) dcs_carry = dcs * f. Order matters: `gf` must still hold f. */
        AscendC::Muls(t3, gf, -1.0f, work);
        AscendC::Adds(t3, t3, 1.0f, work);
        AscendC::Mul(t3, t3, gf, work);
        AscendC::Mul(t3, t3, cprev, work);
        AscendC::Mul(t3, t3, dc, work);

        AscendC::Mul(dc, dc, gf, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        /* Peephole feedback from input/forget gates: dcs_carry += wci*di + wcf*df.
         * This is a correction to the CARRY (after B8), not to dc itself.
         * wco*do was already added before B4/B6 (it affects dci/di/df computation).
         * Broadcast wci/wcf to full plane via gg (dead after B4/B6, reloaded for c_t later). */
        if (usePeephole) {
            for (uint32_t r = 0; r < stripe.count; ++r) {
                AscendC::DataCopy(gg[r * L.hid], wciUB, L.hid);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Mul(gco, gg, t2, work);
            AscendC::Add(dc, dc, gco, work);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (uint32_t r = 0; r < stripe.count; ++r) {
                AscendC::DataCopy(gg[r * L.hid], wcfUB, L.hid);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Mul(gco, gg, t3, work);
            AscendC::Add(dc, dc, gco, work);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        /* Peephole gradient accumulation: dwci += di*c_prev, dwcf += df*c_prev, dwco += do*c_t.
         * di=t2, df=t3, do=go. c_t (cell state value) = fcsGM[t].
         * Must be BEFORE FeedbackToL1 overwrites t2/t3/go.
         * ⚠ Use gi for c_t load (gi is dead after B4/B6). Do NOT use t1 — it holds dci. */
        if (usePeephole) {
            AscendC::DataCopy(gg, fcsGM[gOff], work);
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t r = 0; r < stripe.count; ++r) {
                AscendC::Mul(gco, t2[r * L.hid], cprev[r * L.hid], L.hid);
                AscendC::Add(dwciAcc, dwciAcc, gco, L.hid);
                AscendC::Mul(gco, t3[r * L.hid], cprev[r * L.hid], L.hid);
                AscendC::Add(dwcfAcc, dwcfAcc, gco, L.hid);
                AscendC::Mul(gco, go[r * L.hid], gg[r * L.hid], L.hid);
                AscendC::Add(dwcoAcc, dwcoAcc, gco, L.hid);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        /* dG_t in our internal order I F G O -> t2, t3, t1, go.
         * w's columns follow the same gate_order, so the cube's B-side read
         * at g*H matches dG's slot g by construction. */
        StoreGatePlane(dgGM[sOff], t2, stripe.count, L.hid, 0);
        StoreGatePlane(dgGM[sOff], t3, stripe.count, L.hid, 1);
        StoreGatePlane(dgGM[sOff], t1, stripe.count, L.hid, 2);
        StoreGatePlane(dgGM[sOff], go, stripe.count, L.hid, 3);

        /* (B14) db += sum over rows, accumulated in UB for the whole sweep and flushed ONCE at the
         * end. A per-step atomic add would be 4*T*blockDim round trips for the same answer. */
        for (uint32_t r = 0; r < stripe.count; ++r) {
            AscendC::Add(dbAcc[0 * L.hid], dbAcc[0 * L.hid], t2[r * L.hid], L.hid);
            AscendC::Add(dbAcc[1 * L.hid], dbAcc[1 * L.hid], t3[r * L.hid], L.hid);
            AscendC::Add(dbAcc[2 * L.hid], dbAcc[2 * L.hid], t1[r * L.hid], L.hid);
            AscendC::Add(dbAcc[3 * L.hid], dbAcc[3 * L.hid], go[r * L.hid], L.hid);
        }

        /* The SAME stripe the drain handed us -- L1 has no write arbitration, so that identity is
         * the only thing keeping the two AIVs off each other's bytes. */
        vh::FeedbackToL1<float>(a1, t2, aLay, L.hid, 0 * L.hid / C0F, stripe);
        vh::FeedbackToL1<float>(a1, t3, aLay, L.hid, 1 * L.hid / C0F, stripe);
        vh::FeedbackToL1<float>(a1, t1, aLay, L.hid, 2 * L.hid / C0F, stripe);
        vh::FeedbackToL1<float>(a1, go, aLay, L.hid, 3 * L.hid / C0F, stripe);

        sh::VecSignalCube();
        sh::VecWaitCube();
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(dh, cUB, work);   // dh for the next (earlier) timestep
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::DataCopy(oHpGM[gRow * L.hid], dh, work);
    AscendC::DataCopy(oCspGM[gRow * L.hid], dc, work);
    AscendC::PipeBarrier<PIPE_ALL>();

    /* Write peephole gradient partials to workspace (deterministic reduction after SyncAll). */
    if (usePeephole) {
        AscendC::DataCopy(oWciG, dwciAcc, L.hid);
        AscendC::DataCopy(oWcfG, dwcfAcc, L.hid);
        AscendC::DataCopy(oWcoG, dwcoAcc, L.hid);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    AscendC::PipeBarrier<PIPE_ALL>();
    /* ⚠ FLUSH ON THE PRODUCER, for the buffer this core WROTE. Phases B and C re-read dG from the
     * CUBE's MTE2, and the cube's tiles do not follow this AIV's row split. Doing this on the
     * consumer instead has been measured, repeatedly, to be worse than doing nothing. */
    AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE>(dgGM);
}

/* =============================================================================================
 * Phase B -- dX[t, b, :] = dG[t, b, :] @ w[0:I]^T
 *
 * ⚠ B IS `w[0:I]` READ AS [N=I, K=4H]. TF's fused weight is already in exactly the layout the
 * transposing-free loader wants; `ch::SplitBFromNK` does the rest. K is blocked BY GATE, so the
 * four B tiles of one i-chunk stay resident across the entire time loop.
 *
 * ⚠ A's rows are (t, r) flattened T-MAJOR -- row = (t - t0)*mBlk + r. The forward's projection uses
 * the opposite order for a reason that does not apply here (it needs its Fixpipe M split to line up
 * with the recurrence's row split), and t-major has the property that a SHORT LAST CHUNK leaves no
 * holes -- so tChunk need not divide T.
 * =========================================================================================== */
__aicore__ inline void DxCube(AscendC::GlobalTensor<float> wGM, AscendC::GlobalTensor<float> dgGM,
                              uint32_t blockBase, const Layout& L, uint32_t gateOrder)
{
    (void)gateOrder;
    AscendC::LocalTensor<float> a1(AscendC::TPosition::A1, 0, L.dxA1);
    AscendC::LocalTensor<float> a2(AscendC::TPosition::A2, 0, L.dxA2);
    AscendC::LocalTensor<float> b2(AscendC::TPosition::B2, 0, L.dxB);
    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, 0, L.dxC);
    AscendC::LocalTensor<float> cub(AscendC::TPosition::VECOUT, L.dxCub, L.rowsMaxX * L.iChunk);

    uint32_t gCol[4] = {0, 1, 2, 3};
    if (gateOrder == 1) { gCol[0] = 0; gCol[1] = 2; gCol[2] = 1; gCol[3] = 3; }

    for (uint32_t i0 = 0; i0 < L.in; i0 += L.iChunk) {
        const uint32_t iSz = (L.in - i0 < L.iChunk) ? (L.in - i0) : L.iChunk;
        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.dxBOff[g], L.dxB);
            ch::CopyInNd2Nz<float>(b1, wGM[i0 * L.n4 + gCol[g] * L.hid], iSz, L.hid, L.n4, L.iChunk);
        }
        sh::WaitMte2ToMte1();

        for (uint32_t t0 = 0; t0 < L.seqMax; t0 += L.tcX) {
            const uint32_t tc = (L.seqMax - t0 < L.tcX) ? (L.seqMax - t0) : L.tcX;
            const uint32_t mNow = tc * L.mBlk;
            /* ⚠⚠ THE WAIT COMES BEFORE THE A-TILE LOAD, NOT BEFORE THE DRAIN. `dG` is written by
             * the AIVs, so the cube's MTE2 read of it must be ordered against them -- putting the
             * wait next to the drain (where the only hazard is the UB tile) would let the very
             * first A-tile load race the tail of phase A. One round covers both: the AIVs signal
             * only after flushing dG AND after finishing the previous drained tile. */
            sh::CubeWaitVec();
            for (uint32_t t = 0; t < tc; ++t) {
                /* ⚠ THE ROW OFFSET IS IN ELEMENTS AND ONE NZ ROW IS c0 OF THEM. Writing
                 * `t * mBlk` here (a row count used as an element offset) folds every chunk onto
                 * the first 1/c0 of its slot: it builds, it runs, and dX is wrong by O(1). */
                ch::CopyInNd2Nz<float>(a1[t * L.mBlk * C0F],
                                       dgGM[((t0 + t) * L.mAll + blockBase) * L.n4], L.mBlk, L.n4,
                                       L.n4, mNow);
            }
            sh::WaitMte2ToMte1();
            for (uint32_t g = 0; g < GATES; ++g) {
                AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.dxBOff[g], L.dxB);
                /* ⚠ mNow on ALL THREE of: the tile's parent extent above, SplitA, and Mmad. */
                ch::SplitA<float>(a2, a1[DxATile(mNow, L).ColBlock(g * L.hid / C0F)], mNow, L.hid);
                ch::SplitBFromNK<float>(b2, b1, iSz, L.hid);
                sh::WaitMte1ToM();
                if (g == 0) {
                    ch::MmadPlain(c, a2, b2, mNow, iSz, L.hid);
                } else {
                    ch::MmadAccum(c, a2, b2, mNow, iSz, L.hid);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
            sh::WaitMToFix();
            ch::DrainToUB(cub, c, mNow, iSz, SPLIT);
            sh::CubeSignalVec();
        }
    }
}

__aicore__ inline void DxVector(AscendC::GlobalTensor<float> oXGM, uint32_t blockBase,
                                uint32_t subIdx, const Layout& L)
{
    AscendC::LocalTensor<float> cub(AscendC::TPosition::VECOUT, L.dxCub, L.rowsMaxX * L.iChunk);

    for (uint32_t i0 = 0; i0 < L.in; i0 += L.iChunk) {
        const uint32_t iSz = (L.in - i0 < L.iChunk) ? (L.in - i0) : L.iChunk;
        for (uint32_t t0 = 0; t0 < L.seqMax; t0 += L.tcX) {
            const uint32_t tc = (L.seqMax - t0 < L.tcX) ? (L.seqMax - t0) : L.tcX;
            const uint32_t mNow = tc * L.mBlk;
            const ch::RowStripe st = ch::DrainStripe(mNow, SPLIT, subIdx);
            sh::VecSignalCube();
            sh::VecWaitCube();
            AscendC::PipeBarrier<PIPE_ALL>();
            for (uint32_t r = 0; r < st.count; ++r) {
                const uint32_t row = st.base + r;             // (t, rr) flattened, t-major
                const uint32_t t = row / L.mBlk;
                const uint32_t rr = row % L.mBlk;
                if (t >= tc) {
                    continue;                                 // L0C padding at odd mNow
                }
                AscendC::DataCopy(oXGM[((t0 + t) * L.mAll + blockBase + rr) * L.in + i0],
                                  cub[r * iSz], iSz);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}


/* xhT[j][t*mBlk + r] = xh[t, base+r][j], for the rows THIS AIV owns. Written once, after phase A.
 *
 * ⚠ THE GATHER IS SCALAR, IN UB, AND THAT IS THE CHEAP PART. Only whole runs of `count` floats
 * cross to GM. The first instinct -- one `DataCopy` per element -- moves ZERO BYTES: DataCopy
 * truncates to floor(count*sizeof(T)/32)*32, so a 4-byte transfer is silently a no-op. Anything
 * whose length comes from a user shape goes through DataCopyPad, which takes an exact BYTE count.
 *
 * ⚠ A strided DataCopyPad cannot replace the gather either: its source stride counts 32-BYTE
 * blocks, and the source pitch here is `I` floats, which is not a whole number of them in general.
 */
__aicore__ inline void BuildXhT(AscendC::GlobalTensor<float> xGM, AscendC::GlobalTensor<float> hPrevGM,
                                AscendC::GlobalTensor<float> fhGM, AscendC::GlobalTensor<float> xhTGM,
                                const ch::RowStripe& stripe, uint32_t blockBase, const Layout& L)
{
    if (stripe.count == 0) {
        return;
    }
    AscendC::LocalTensor<float> tmp(AscendC::TPosition::VECCALC, L.xtmp,
                                    L.rowsMax * Max2(L.in, L.hid));
    AscendC::LocalTensor<float> gat(AscendC::TPosition::VECCALC, L.xgat, L.rowsMax);
    const uint32_t gRow = blockBase + stripe.base;

    AscendC::DataCopyExtParams cp;
    cp.blockCount = 1;
    cp.blockLen = (uint32_t)(stripe.count * sizeof(float));   // exact bytes, not 32B multiples
    cp.srcStride = 0;
    cp.dstStride = 0;

    for (uint32_t t = 0; t < L.seqMax; ++t) {
        AscendC::DataCopy(tmp, xGM[(t * L.mAll + gRow) * L.in], stripe.count * L.in);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t j = 0; j < L.in; ++j) {
            for (uint32_t r = 0; r < stripe.count; ++r) {
                gat.SetValue(r, tmp.GetValue(r * L.in + j));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(xhTGM[j * L.kTot + t * L.mBlk + stripe.base], gat, cp);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        /* h_{t-1}: the `h_prev` INPUT at t == 0, the forward's saved `h` plane afterwards. */
        if (t == 0) {
            AscendC::DataCopy(tmp, hPrevGM[gRow * L.hid], stripe.count * L.hid);
        } else {
            AscendC::DataCopy(tmp, fhGM[((t - 1) * L.mAll + gRow) * L.hid], stripe.count * L.hid);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        for (uint32_t j = 0; j < L.hid; ++j) {
            for (uint32_t r = 0; r < stripe.count; ++r) {
                gat.SetValue(r, tmp.GetValue(r * L.hid + j));
            }
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopyPad(xhTGM[(L.in + j) * L.kTot + t * L.mBlk + stripe.base], gat, cp);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
    /* ⚠ Flush on the PRODUCER, for the buffer this core wrote -- the cube reads it next, and its
     * tiles do not follow this AIV's row split. */
    AscendC::DataCacheCleanAndInvalid<float, AscendC::CacheLine::ENTIRE_DATA_CACHE>(xhTGM);
}

/* =============================================================================================
 * Phase C -- dW[j, n] += sum over (t, b) of xh[t,b,j] * dG[t,b,n]
 *
 * ⚠⚠ THE A SIDE IS THE TRANSPOSED ONE, AND IT HAS TO BE MATERIALISED. Mmad's A operand must come
 * from an L1 tile that is the NZ image of [M, K], and both candidates (xh and dG) are stored
 * [K, ...]. The mirror of `ch::SplitBFromNK` -- LoadDataWithTranspose into L0A -- DOES NOT EXIST on
 * this part; it leaves L0A untouched and the Mmad silently multiplies the previous launch's tile.
 * So `BuildXhT` below writes xh^T into workspace and the A side is then an ordinary straight load.
 * ⚠ The slice is PER CLUSTER and its k axis is (t, b) with b restricted to this cluster's rows, so
 * consecutive timesteps are CONTIGUOUS in it. A global [I+H, T*B] buffer would put mBlk-wide runs
 * B apart, and mBlk < c0 would then straddle NZ column blocks -- the tile could not be loaded at
 * all. Same total bytes either way.
 *
 * ⚠ K IS THE FLATTENED (t, b) AXIS. The reduction over time happens inside the cube's K loop --
 * there is no per-timestep accumulator, and none would fit: a resident [I+H, 4H] L0C tile is 512 KB
 * at I=H=128 against L0C's 256 KB.
 *
 * ⚠ THE TWO HALVES OF `w` TAKE DIFFERENT A SOURCES. Rows [0, I) pair with `x`; rows [I, I+H) pair
 * with `h_{t-1}`, which is the `h_prev` INPUT at t == 0 and the saved `h` plane afterwards. There
 * is no concatenated `xh` buffer anywhere, and there does not need to be -- the halves are two
 * independent GEMMs over the same B operand.
 * =========================================================================================== */
__aicore__ inline void DwCube(AscendC::GlobalTensor<float> xhTGM, AscendC::GlobalTensor<float> dgGM,
                              uint32_t blockBase, const Layout& L)
{
    AscendC::LocalTensor<float> a1(AscendC::TPosition::A1, 0, L.dwA1);
    AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.dwBOff, L.dwB1);
    AscendC::LocalTensor<float> a2(AscendC::TPosition::A2, 0, L.dwA2);
    AscendC::LocalTensor<float> b2(AscendC::TPosition::B2, 0, L.dwB2);
    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, 0, L.dwC);
    AscendC::LocalTensor<float> cub(AscendC::TPosition::VECOUT, L.dwCub,
                                    ch::CeilDiv(L.jChunk, 2) * L.hid);

    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t jTot = (half == 0) ? L.in : L.hid;
        const uint32_t jBase = (half == 0) ? 0 : L.in;
        for (uint32_t j0 = 0; j0 < jTot; j0 += L.jChunk) {
            const uint32_t jSz = (jTot - j0 < L.jChunk) ? (jTot - j0) : L.jChunk;
            for (uint32_t g = 0; g < GATES; ++g) {
                bool first = true;
                /* ⚠ THE WAIT OPENS THE ROUND, before the A tile is read: xh^T is written by the
                 * AIVs, so the cube's MTE2 read of it must be ordered against them. It also serves
                 * as the WAR guard on the drained UB tile -- the AIVs signal only after finishing
                 * the previous one. */
                sh::CubeWaitVec();
                for (uint32_t t0 = 0; t0 < L.seqMax; t0 += L.tcW) {
                    const uint32_t tc = (L.seqMax - t0 < L.tcW) ? (L.seqMax - t0) : L.tcW;
                    const uint32_t kNow = tc * L.mBlk;
                    /* A comes out of the materialised xh^T -- ONE copy, because this cluster's
                     * (t, b) columns are contiguous there by construction. The B side still needs
                     * one copy per timestep: dG is [T, B, 4H] and only mBlk of its rows are ours. */
                    ch::CopyInNd2Nz<float>(a1, xhTGM[(jBase + j0) * L.kTot + t0 * L.mBlk], jSz,
                                           kNow, L.kTot, jSz);
                    for (uint32_t t = 0; t < tc; ++t) {
                        const uint32_t tt = t0 + t;
                        ch::CopyInNd2Nz<float>(b1[t * L.mBlk * C0F],
                                               dgGM[(tt * L.mAll + blockBase) * L.n4 + g * L.hid],
                                               L.mBlk, L.hid, L.n4, L.kW);
                    }
                    sh::WaitMte2ToMte1();
                    /* ⚠ THE PARENT EXTENT, NOT THE CHUNK, IN BOTH SPLITS (L.jChunk and L.kW): the
                     * fractal stride they walk belongs to the tile as ALLOCATED. Mmad below is the
                     * one that gets the real extent, and the K tail is free -- `mp.k` is honoured
                     * exactly and pad lanes do not contribute. */
                    /* ⚠⚠ `jSz`, NOT `L.jChunk`, AND THE L1 TILE ABOVE IS BUILT AT `jSz` TOO.
                     * `ch::SplitA` derives BOTH strides from the one `m` it is given: srcStride
                     * (how the L1 tile is blocked) and dstStride (how L0A will be blocked). Mmad
                     * then reads L0A with a stride implied by `mp.m`. So the tile's parent extent,
                     * SplitA's `m` and Mmad's `m` must ALL be the same number -- giving SplitA the
                     * ALLOCATED extent while Mmad gets the real one lays L0A out for 4 row blocks
                     * and reads it as 2. Measured: with I=32 and jChunk=64 the h half (jSz == 64 ==
                     * jChunk) was exact to 1.9e-07 while the x half (jSz == 32) was off by 62%.
                     * ⚠ `ch::SplitB` is NOT symmetric here -- its L0B block stride is nRep*256,
                     * independent of k -- so passing it the parent `L.kW` is correct. */
                    ch::SplitA<float>(a2, a1, jSz, kNow);
                    ch::SplitB<float>(b2, b1, L.kW, L.hid);
                    sh::WaitMte1ToM();
                    if (first) {
                        ch::MmadPlain(c, a2, b2, jSz, L.hid, kNow);
                        first = false;
                    } else {
                        ch::MmadAccum(c, a2, b2, jSz, L.hid, kNow);
                    }
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                sh::WaitMToFix();
                ch::DrainToUB(cub, c, jSz, L.hid, SPLIT);
                /* ⚠ WITHOUT THIS THE NEXT ROUND'S Mmad OVERWRITES L0C WHILE THIS DRAIN IS STILL
                 * READING IT. Phases A and B get away without it only because their next round
                 * opens with `CubeWaitVec`, which is a full PipeBarrier; phase C's wait sits just
                 * before the drain, so nothing separates the drain from the following Mmad. */
                sh::WaitFixToM();
                sh::CubeSignalVec();
            }
        }
    }
}

__aicore__ inline void DwVector(AscendC::GlobalTensor<float> wParGM, uint32_t subIdx, const Layout& L,
                                uint32_t gateOrder)
{
    uint32_t gCol[4] = {0, 1, 2, 3};
    if (gateOrder == 1) { gCol[0] = 0; gCol[1] = 2; gCol[2] = 1; gCol[3] = 3; }

    AscendC::LocalTensor<float> cub(AscendC::TPosition::VECOUT, L.dwCub,
                                    ch::CeilDiv(L.jChunk, 2) * L.hid);

    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t jTot = (half == 0) ? L.in : L.hid;
        const uint32_t jBase = (half == 0) ? 0 : L.in;
        for (uint32_t j0 = 0; j0 < jTot; j0 += L.jChunk) {
            const uint32_t jSz = (jTot - j0 < L.jChunk) ? (jTot - j0) : L.jChunk;
            const ch::RowStripe st = ch::DrainStripe(jSz, SPLIT, subIdx);
            for (uint32_t g = 0; g < GATES; ++g) {
                sh::VecSignalCube();
                sh::VecWaitCube();
                AscendC::PipeBarrier<PIPE_ALL>();
                for (uint32_t r = 0; r < st.count; ++r) {
                    AscendC::DataCopy(wParGM[(jBase + j0 + st.base + r) * L.n4 + gCol[g] * L.hid],
                                      cub[r * L.hid], L.hid);
                }
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

/* =============================================================================================
 * Deterministic reduction helpers -- called by cluster 0's AIV-0 after SyncAll<true>().
 * Each reads per-cluster partials from workspace and sums them in a fixed order.
 * =========================================================================================== */

__aicore__ inline void ReduceWGrad(AscendC::GlobalTensor<float> oWGM,
                                    AscendC::GlobalTensor<float> wsGM,
                                    __gm__ BlockLstmGradTilingData* tdp, const Layout& L)
{
    AscendC::LocalTensor<float> acc(AscendC::TPosition::VECCALC, L.t1, L.hid);
    AscendC::LocalTensor<float> tmp(AscendC::TPosition::VECCALC, L.t2, L.hid);

    uint32_t gCol[4] = {0, 1, 2, 3};
    if (tdp->gateOrder == 1) { gCol[0] = 0; gCol[1] = 2; gCol[2] = 1; gCol[3] = 3; }

    for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t jTot = (half == 0) ? L.in : L.hid;
        const uint32_t jBase = (half == 0) ? 0 : L.in;
        for (uint32_t j = 0; j < jTot; ++j) {
            for (uint32_t g = 0; g < GATES; ++g) {
                AscendC::Duplicate(acc, 0.0f, L.hid);
                for (uint32_t c = 0; c < tdp->blockDim; ++c) {
                    AscendC::DataCopy(tmp, wsGM[tdp->offWPar + (size_t)c * (L.in + L.hid) * L.n4 +
                                               (jBase + j) * L.n4 + gCol[g] * L.hid], L.hid);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::Add(acc, acc, tmp, L.hid);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
                AscendC::DataCopy(oWGM[(jBase + j) * L.n4 + gCol[g] * L.hid], acc, L.hid);
            }
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void ReduceBGrad(AscendC::GlobalTensor<float> oBGM,
                                    AscendC::GlobalTensor<float> wsGM,
                                    __gm__ BlockLstmGradTilingData* tdp, const Layout& L)
{
    AscendC::LocalTensor<float> acc(AscendC::TPosition::VECCALC, L.t1, L.hid);
    AscendC::LocalTensor<float> tmp(AscendC::TPosition::VECCALC, L.t2, L.hid);

    uint32_t gCol[4] = {0, 1, 2, 3};
    if (tdp->gateOrder == 1) { gCol[0] = 0; gCol[1] = 2; gCol[2] = 1; gCol[3] = 3; }

    for (uint32_t g = 0; g < GATES; ++g) {
        AscendC::Duplicate(acc, 0.0f, L.hid);
        for (uint32_t c = 0; c < tdp->blockDim * 2; ++c) {
            AscendC::DataCopy(tmp, wsGM[tdp->offBPar + (size_t)c * L.n4 + g * L.hid], L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(acc, acc, tmp, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::DataCopy(oBGM[gCol[g] * L.hid], acc, L.hid);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void ReducePeepGrad(__gm__ float* wciOut, __gm__ float* wcfOut,
                                      __gm__ float* wcoOut,
                                      AscendC::GlobalTensor<float> wsGM,
                                      __gm__ BlockLstmGradTilingData* tdp, const Layout& L)
{
    AscendC::LocalTensor<float> acc(AscendC::TPosition::VECCALC, L.t1, L.hid);
    AscendC::LocalTensor<float> tmp(AscendC::TPosition::VECCALC, L.t2, L.hid);

    __gm__ float* peepOut[3] = {wciOut, wcfOut, wcoOut};

    for (uint32_t p = 0; p < 3; ++p) {
        AscendC::Duplicate(acc, 0.0f, L.hid);
        for (uint32_t c = 0; c < tdp->blockDim * 2; ++c) {
            AscendC::DataCopy(tmp, wsGM[tdp->offPeepPar + (size_t)c * 3 * L.hid + p * L.hid], L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Add(acc, acc, tmp, L.hid);
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::GlobalTensor<float> outGT;
        outGT.SetGlobalBuffer(peepOut[p]);
        AscendC::DataCopy(outGT, acc, L.hid);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

}   // namespace blg

#endif   // BLSTM_GRAD_IMPL_H
