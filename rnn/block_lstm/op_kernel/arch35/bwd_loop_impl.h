/* bwd_loop_impl.h -- device half of the persistent LSTM backward sweep, shared by two callers.
 *
 * Split out of lstm_bwd_loop_raw.asc so a consumer outside this paradigm can launch the SAME kernel the
 * probe verifies, rather than a copy of it. `<<<>>>` is bisheng-only sugar and requires kernel and
 * launcher in one translation unit, so each caller supplies its own host half and includes this.
 *
 * ⚠ Compile with -DENABLE_CV_COMM_VIA_SSBUF=1 -D__MIX_CORE_AIC_RATION__=2. They assert AIC:AIV==2,
 * i.e. they are part of BEING a __mix__(1,2) kernel, not a tuning knob. Without them the L0C->UB
 * drain silently no-ops AND CopyUbufToCbuf degrades to a GM round trip plus a cross-core RPC --
 * both of which read as "the fusion bought nothing", not as an error.
 */
#ifndef BWD_LOOP_IMPL_H
#define BWD_LOOP_IMPL_H

/* THE KERNEL. Originally and still verified by lstm_bwd_loop_raw.asc -- the LSTM BACKWARD sweep as ONE persistent __mix__(1,2) kernel on Ascend 950PR.
 *
 * WHY THIS EXISTS
 * ---------------
 * A per-timestep dispatch of this backward spends 38% of its device time in 68 T-serial GEMMs of ~4 us each, and they
 * cannot be batched away: `dh_{t-1} = dG_t @ W_hh` is the recurrence. The only way to remove them
 * is to stop launching them -- put the whole reverse sweep in one kernel with W_hh resident.
 *
 * PERSISTENCE IS THE PRECONDITION, NOT THE OPTIMISATION. Keeping W_hh in L1 only pays if the L1
 * tile survives across timesteps; a per-step launch re-stages it every time and gains nothing. The
 * same goes for dc, which here never leaves UB.
 *
 * ⚠ It is only LEGAL to do this because the recurrence is per-row independent: dh_t[b] depends
 * only on dh_{t+1}[b], and W_hh is read-only and shared. So no cross-block barrier is ever needed
 * -- and the cheapest synchronisation is the kind that never happens. ⚠ An earlier version of this
 * note said `AscendC::SyncAll()` was a measured no-op under a raw <<<>>> launch; that was WRONG and
 * is corrected in ../references/rnn-launch-economics.md. It is a real grid barrier (~0.30 us). The
 * conclusion is unchanged and the reason is different: a design partitioned on any other axis would
 * need one of those PER TIMESTEP, so its cost would scale with T. This file keeps blockDim=1 to isolate the recurrence from the multicore axis, the
 * same way lstm_loop_raw.asc does; batch-row partitioning is the separate, sync-free step.
 *
 * WHAT STAYS OUTSIDE, AND WHY
 * ---------------------------
 * dW_ih / dW_hh / dX are ONE GEMM each over all T, and db one reduction (proved as an identity in
 * a double-precision CPU reference). They reduce across batch AND time, i.e. across blocks -- exactly
 * the barrier that does not exist. They stay as 4 aten calls. Only dG_t is written to GM here.
 *
 * OPERANDS ARE FP32, AND THAT COST A WHOLE PROBE
 * ----------------------------------------------
 * This kernel agrees with a CPU reference to ~2e-07; fp16 cube operands would take that to ~1e-03. Everything in
 * this directory is fp16 operands, and fp32 did not work on the raw path until ch::SplitB was
 * fixed to dispatch on sizeof(T). ⚠ Both of that dispatch's frac-gap parameters are FORMULAS (`kFrac-1` and `nRep-1`), and each
 * first read as the constant 1 because it is 1 at the shape it was pinned on -- see cube_helper.h.
 *
 * SHAPE, AND WHY K IS TILED BY GATE
 * ---------------------------------
 * The GEMM is dG_t[B, 4H] @ W_hh[4H, H]: M=B, K=4H, N=H. At fp32, L0A would need B*4H*4 and L0B
 * 4H*H*4 -- 128 KB and 256 KB at B=64/H=128, against 64 KB each. So K is tiled, and the natural
 * tile is ONE GATE (K=H): dh = sum_g dG_t[:, gH:(g+1)H] @ W_hh[gH:(g+1)H, :]. Four Mmads
 * accumulating into one L0C.
 *
 * Both slices are free, which is why this tiling and no other:
 *   A  the gate is a COLUMN range of [B,4H], i.e. whole NZ column blocks -> a plain sub-tensor
 *   B  the gate is a ROW range of [4H,H], which is NOT contiguous in NZ -- so W_hh is staged as
 *      FOUR compact [H,H] NZ tiles, one per gate, and each SplitB is then a self-contained call.
 *      Slicing rows out of one big NZ tile instead would need the PARENT's srcStride, which
 *      ch::SplitB derives from its own `k` argument and would therefore get wrong.
 *
 * SYNC (the AIV leads, as it does in the forward)
 * -------------------------------------------------------------------------
 *   AIV   compute dG_t -> feed back to L1 -> VecSignalCube -> VecWaitCube -> read dh from cUB
 *   AIC   CubeWaitVec -> SplitA/SplitB/Mmad x4 -> drain L0C->UB -> CubeSignalVec
 * Both AIVs must set the V2C flag (it is a barrier, not a counter) and the cube consumes it once.
 * A subcore owning no rows still rides every round.
 *
 *   ./build_raw.sh --npu lstm_bwd_loop_raw            # then run the binary with B I H T as argv
 */
#include "kernel_operator.h"
#include "cube_helper.h"
#include "vec_helper.h"
#include "sync_helper.h"

#ifndef SPLITM
#define SPLITM 1
#endif
#ifndef DEFB
#define DEFB 64
#endif
#ifndef DEFH
#define DEFH 128
#endif
#ifndef DEFT
#define DEFT 4
#endif
static constexpr bool SPLIT = (SPLITM != 0);
static constexpr uint32_t GATES = 4;
static constexpr uint32_t C0F = ch::C0_BYTES / sizeof(float);   // 8 for fp32

/* One [rows, H] plane of a gate-minor [rows, GATES*H] block in GM, and its inverse. Doing this
 * with a strided DataCopy rather than a contiguous load plus vh::GatherPlane is what keeps the UB
 * budget in range: the interleaved [rows, 4H] staging buffer would cost 4 planes on the way in and
 * 4 more on the way out, and the budget below has no room for eight. */
__aicore__ inline void LoadGatePlane(const AscendC::LocalTensor<float>& dst,
                                     const AscendC::GlobalTensor<float>& gm, uint32_t rows,
                                     uint32_t hid, uint32_t g)
{
    AscendC::DataCopyParams cp;
    cp.blockCount = (uint16_t)rows;
    cp.blockLen = (uint16_t)(hid * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.srcStride = (uint16_t)((GATES * hid - hid) * sizeof(float) / AscendC::ONE_BLK_SIZE);
    cp.dstStride = 0;
    AscendC::DataCopy(dst, gm[g * hid], cp);
}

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


/* Rows per cluster: the largest divisor of B that keeps the cluster count at or below `maxBlocks`
 * and leaves at least 2 rows (one per AIV under SplitM). Exact division on purpose -- see the
 * Layout note. */
CH_BOTH uint32_t PickRowsPerBlock(uint32_t b, uint32_t maxBlocks)
{
    if (b < 2) {
        return b;
    }
    uint32_t hi = (b / 2 < maxBlocks) ? (b / 2) : maxBlocks;
    for (uint32_t nb = hi; nb >= 1; --nb) {
        if (b % nb == 0) {
            return b / nb;
        }
    }
    return b;
}

/* ---------------------------------------------------------------------------------------------
 * Layout. Both cores construct this from the same scalars, which is how they agree on every
 * address without exchanging any.
 * ------------------------------------------------------------------------------------------- */
struct Layout {
    uint32_t b, hid, steps;
    uint32_t mAll;             // FULL batch -- GM row stride. Distinct from `m` on purpose.
    uint32_t m, k, n;          // the GEMM as ONE BLOCK sees it: [mBlk, 4H] x [4H, H]
    uint32_t rowsMax, plane;   // per-AIV allocation
    uint32_t aElems, bElems, cElems;
    uint32_t bOff[GATES], l1Bytes;
    uint32_t dh, dc, cprev, ccur, gi, gf, gg, go, tc, t1, t2, t3, msk, ubBytes;

    /* ⚠ `mBlk` is the rows ONE CLUSTER owns, and every on-chip extent below is built from it, not
     * from the batch. Getting blockDim=1 measured first was the point: the persistent kernel at
     * one cluster cost 666 us against the 268 us of per-step launches it replaced, because it used
     * 1 of 36 clusters. Removing launches does not pay if it also removes the machine.
     * ⚠ mBlk MUST divide the batch exactly. A ragged tail would make SplitA's srcStride differ
     * between the full blocks and the last one -- the same parent-vs-child stride confusion that
     * broke ch::SplitB for fp32; the host picks a divisor instead. */
    CH_BOTH Layout(uint32_t bIn, uint32_t hIn, uint32_t tIn, uint32_t mBlk)
        : b(bIn), hid(hIn), steps(tIn), mAll(bIn), m(mBlk), k(GATES * hIn), n(hIn),
          rowsMax(SPLIT ? ch::CeilDiv(mBlk, 2) : mBlk),
          plane((SPLIT ? ch::CeilDiv(mBlk, 2) : mBlk) * hIn)
    {
        // per-gate chunk footprints (K = hid), NOT the full K -- see the header note on tiling
        aElems = ch::CeilDiv(hid, C0F) * ch::CeilAlign(m, ch::CUBE_BLOCK) * C0F;
        bElems = ch::CeilDiv(n, C0F) * ch::CeilAlign(hid, ch::CUBE_BLOCK) * C0F;
        cElems = ch::CeilAlign(m, ch::CUBE_BLOCK) * ch::CeilAlign(n, ch::CUBE_BLOCK);

        ch::Bump l1;
        l1.TakeT<float>(ch::CeilDiv(k, C0F) * ch::CeilAlign(m, ch::CUBE_BLOCK) * C0F);   // A at 0
        for (uint32_t g = 0; g < GATES; ++g) {
            bOff[g] = l1.TakeT<float>(bElems);
        }
        l1Bytes = l1.cur;

        ch::Bump ub(ch::CeilAlign(rowsMax * n * sizeof(float), ch::C0_BYTES));   // cUB sits at 0
        dh = ub.TakeT<float>(plane);
        dc = ub.TakeT<float>(plane);
        cprev = ub.TakeT<float>(plane);
        ccur = ub.TakeT<float>(plane);
        gi = ub.TakeT<float>(plane);
        gf = ub.TakeT<float>(plane);
        gg = ub.TakeT<float>(plane);
        go = ub.TakeT<float>(plane);
        tc = ub.TakeT<float>(plane);
        t1 = ub.TakeT<float>(plane);
        t2 = ub.TakeT<float>(plane);
        t3 = ub.TakeT<float>(plane);
        msk = ub.TakeT<uint8_t>(plane);
        ubBytes = ub.cur;
    }
};

/* The shared L1 A-tile, [B, 4H] NZ. Gate g owns column blocks [g*H/C0F, (g+1)*H/C0F).
 * ⚠ H must be a multiple of C0F or two gates share a column block and the writers collide. */
__aicore__ inline ch::NzLayout ATileLayout(const Layout& L)
{
    return ch::NzLayout(L.m, L.k, C0F, L.m);
}

/* ---------------------------------------------------------------------------------------------
 * Cube half
 * ------------------------------------------------------------------------------------------- */
__aicore__ inline void CubeLoop(AscendC::GlobalTensor<float> wGM, AscendC::LocalTensor<float> cUB,
                                const Layout& L)
{
    AscendC::LocalTensor<float> a1(AscendC::TPosition::A1, 0, ch::CeilDiv(L.k, C0F) * ch::CeilAlign(L.m, ch::CUBE_BLOCK) * C0F);
    AscendC::LocalTensor<float> a2(AscendC::TPosition::A2, 0, L.aElems);
    AscendC::LocalTensor<float> b2(AscendC::TPosition::B2, 0, L.bElems);
    AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, 0, L.cElems);
    const ch::NzLayout aLay = ATileLayout(L);

    /* Hoisted out of the timestep loop: W_hh reaches L1 once for the whole sequence. This is the
     * entire point of the kernel being persistent. Four compact [H,H] NZ tiles, because a gate is
     * a ROW range of [4H,H] and row ranges are not contiguous in NZ. */
    for (uint32_t g = 0; g < GATES; ++g) {
        AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.bOff[g], L.bElems);
        ch::CopyInNd2Nz<float>(b1, wGM[g * L.hid * L.n], L.hid, L.n, L.n, L.hid);
    }
    sh::WaitMte2ToMte1();

    for (uint32_t s = 0; s < L.steps; ++s) {
        sh::CubeWaitVec();   // dG_t has landed in L1 (and the AIVs are done reading cUB)

        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.bOff[g], L.bElems);
            ch::SplitA<float>(a2, a1[aLay.ColBlock(g * L.hid / C0F)], L.m, L.hid);
            ch::SplitB<float>(b2, b1, L.hid, L.n);
            sh::WaitMte1ToM();
            if (g == 0) {
                ch::MmadPlain(c, a2, b2, L.m, L.n, L.hid);
            } else {
                ch::MmadAccum(c, a2, b2, L.m, L.n, L.hid);
            }
            /* ⚠ The next gate reuses L0A/L0B, so its MTE1 loads must not overtake this Mmad's
             * reads. Without this the last gate silently wins parts of the earlier ones. */
            AscendC::PipeBarrier<PIPE_ALL>();
        }
        sh::WaitMToFix();
        ch::DrainToUB(cUB, c, L.m, L.n, SPLIT);
        sh::CubeSignalVec();
    }
}

/* ---------------------------------------------------------------------------------------------
 * Vector half. Gate order is PyTorch's i, f, g, o; `store` holds them POST-activation.
 * ------------------------------------------------------------------------------------------- */
__aicore__ inline void VectorLoop(AscendC::LocalTensor<float> cUB, const ch::RowStripe& stripe,
                                  uint32_t blockBase,
                                  AscendC::GlobalTensor<float> gyGM, AscendC::GlobalTensor<float> ghnGM,
                                  AscendC::GlobalTensor<float> gcnGM, AscendC::GlobalTensor<float> cPrevGM,
                                  AscendC::GlobalTensor<float> cCurGM, AscendC::GlobalTensor<float> storeGM,
                                  AscendC::GlobalTensor<float> dgGM, AscendC::GlobalTensor<float> dh0GM,
                                  AscendC::GlobalTensor<float> dc0GM, AscendC::GlobalTensor<float> gcsGM,
                                  AscendC::GlobalTensor<float> coGM,
                                  uint32_t wantCsGrad, uint32_t haveCo, const Layout& L)
{
    AscendC::LocalTensor<float> dh(AscendC::TPosition::VECCALC, L.dh, L.plane);
    AscendC::LocalTensor<float> dc(AscendC::TPosition::VECCALC, L.dc, L.plane);
    AscendC::LocalTensor<float> cprev(AscendC::TPosition::VECCALC, L.cprev, L.plane);
    AscendC::LocalTensor<float> ccur(AscendC::TPosition::VECCALC, L.ccur, L.plane);
    AscendC::LocalTensor<float> gi(AscendC::TPosition::VECCALC, L.gi, L.plane);
    AscendC::LocalTensor<float> gf(AscendC::TPosition::VECCALC, L.gf, L.plane);
    AscendC::LocalTensor<float> gg(AscendC::TPosition::VECCALC, L.gg, L.plane);
    AscendC::LocalTensor<float> go(AscendC::TPosition::VECCALC, L.go, L.plane);
    AscendC::LocalTensor<float> tc(AscendC::TPosition::VECCALC, L.tc, L.plane);
    AscendC::LocalTensor<float> t1(AscendC::TPosition::VECCALC, L.t1, L.plane);
    AscendC::LocalTensor<float> t2(AscendC::TPosition::VECCALC, L.t2, L.plane);
    AscendC::LocalTensor<float> t3(AscendC::TPosition::VECCALC, L.t3, L.plane);
    AscendC::LocalTensor<uint8_t> msk(AscendC::TPosition::VECCALC, L.msk, L.plane);
    AscendC::LocalTensor<float> a1(AscendC::TPosition::A1, 0, ch::CeilDiv(L.k, C0F) * ch::CeilAlign(L.m, ch::CUBE_BLOCK) * C0F);

    const uint32_t work = stripe.count * L.hid;
    const uint32_t gRow = blockBase + stripe.base;    // GLOBAL row this AIV starts at
    const uint32_t rowOff = gRow * L.hid;
    const ch::NzLayout aLay = ATileLayout(L);

    /* ⚠ A subcore that owns no rows still has to ride EVERY round: the V2C flag is a barrier and
     * needs both subcores, or the cube waits forever -- measured: a subcore that skips the barrier stalls its partner. */
    if (stripe.count == 0) {
        for (uint32_t s = 0; s < L.steps; ++s) {
            sh::VecSignalCube();
            sh::VecWaitCube();
        }
        return;
    }

    // dh and dc are seeded once and then carried in UB for the whole sweep -- no GM round trip.
    AscendC::DataCopy(dh, ghnGM[rowOff], work);
    AscendC::DataCopy(dc, gcnGM[rowOff], work);
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint32_t s = 0; s < L.steps; ++s) {
        const uint32_t t = L.steps - 1 - s;            // REVERSE sweep
        const uint32_t gOff = (t * L.mAll + gRow) * L.hid;
        const uint32_t sOff = (t * L.mAll + gRow) * GATES * L.hid;

        AscendC::DataCopy(t1, gyGM[gOff], work);
        /* ⚠ PER-STEP grad on c, distinct from the `gcn` SEED. torch only ever hands a gradient at
         * the far end (`grad_cy`), so dc is seeded once and carried; TF's BlockLSTMGrad instead
         * takes a whole `cs_grad[T,B,H]` and does `dcs_in = carry + cs_grad[t]` every step. That
         * is not expressible through the seed, hence this arm. Loaded HERE, in the same MTE2 group
         * as gy, so it costs one barrier-free extra copy rather than a stall in the middle of the
         * vector chain. `t2` is free until TanhVec below reuses it. */
        if (wantCsGrad != 0) {
            AscendC::DataCopy(t2, gcsGM[gOff], work);
        }
        AscendC::DataCopy(cprev, cPrevGM[gOff], work);
        /* ⚠ STORE-vs-RECOMPUTE, and it is NOT a trade of bandwidth for arithmetic. `c_t` is loaded
         * for exactly one purpose -- feeding the tanh below -- so when the forward already saved
         * `co = tanh(c_t)`, reading it REPLACES the `c_t` load rather than adding to it. Same bytes
         * on MTE2, minus the whole TanhVec. The cost sits on the forward, which then has to write
         * the `co` plane every step; both halves have to be weighed together. */
        if (haveCo != 0) {
            AscendC::DataCopy(tc, coGM[gOff], work);
        } else {
            AscendC::DataCopy(ccur, cCurGM[gOff], work);
        }
        LoadGatePlane(gi, storeGM[sOff], stripe.count, L.hid, 0);
        LoadGatePlane(gf, storeGM[sOff], stripe.count, L.hid, 1);
        LoadGatePlane(gg, storeGM[sOff], stripe.count, L.hid, 2);
        LoadGatePlane(go, storeGM[sOff], stripe.count, L.hid, 3);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Add(dh, dh, t1, work);                       // dh_t = dh_carry + gy[t]
        if (wantCsGrad != 0) {
            AscendC::Add(dc, dc, t2, work);                   // dcs_in = dc_carry + cs_grad[t]
        }
        if (haveCo == 0) {
            vh::TanhVec(tc, ccur, t1, t2, t3, msk, work);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        /* dc_t = dc + dh * o * (1 - tanh(c_t)^2).  Must happen BEFORE `go` is overwritten. */
        AscendC::Mul(t1, tc, tc, work);
        AscendC::Muls(t1, t1, -1.0f, work);
        AscendC::Adds(t1, t1, 1.0f, work);
        AscendC::Mul(t1, t1, go, work);
        AscendC::Mul(t1, t1, dh, work);
        AscendC::Add(dc, dc, t1, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        /* dGo = dh * tanh(c_t) * o * (1-o)  -- lands in `go`, whose o is dead afterwards. */
        AscendC::Mul(t1, dh, tc, work);
        AscendC::Muls(t2, go, -1.0f, work);
        AscendC::Adds(t2, t2, 1.0f, work);
        AscendC::Mul(t2, t2, go, work);
        AscendC::Mul(go, t1, t2, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        /* dGg = dc_t * i * (1 - g^2)  -> t1     and     dGi = dc_t * g * i * (1-i)  -> t2.
         * ⚠ Both read i AND g, so neither may be written in place; that is why these two need
         * temporaries while dGo and dGf do not. */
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

        /* dGf = dc_t * c_prev * f * (1-f) -> t3, then dc_{t-1} = dc_t * f. Order matters: `gf`
         * still has to hold f for the second line. */
        AscendC::Muls(t3, gf, -1.0f, work);
        AscendC::Adds(t3, t3, 1.0f, work);
        AscendC::Mul(t3, t3, gf, work);
        AscendC::Mul(t3, t3, cprev, work);
        AscendC::Mul(t3, t3, dc, work);
        AscendC::Mul(dc, dc, gf, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        // dG_t in gate order i, f, g, o -> t2, t3, t1, go
        StoreGatePlane(dgGM[sOff], t2, stripe.count, L.hid, 0);
        StoreGatePlane(dgGM[sOff], t3, stripe.count, L.hid, 1);
        StoreGatePlane(dgGM[sOff], t1, stripe.count, L.hid, 2);
        StoreGatePlane(dgGM[sOff], go, stripe.count, L.hid, 3);

        /* The SAME stripe the drain handed us -- L1 has no write arbitration, so that identity is
         * the only thing keeping the two AIVs off each other's bytes (ch::RowStripe). */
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

    // After the last round dh holds dG_0 @ W_hh (= grad of h0) and dc holds grad of c0.
    AscendC::DataCopy(dh0GM[rowOff], dh, work);
    AscendC::DataCopy(dc0GM[rowOff], dc, work);
}

/* ------------------------------------------------------------------------------------------- */

__global__ __mix__(1, 2) void lstm_bwd_loop_raw(__gm__ uint8_t* gy, __gm__ uint8_t* ghn,
                                                __gm__ uint8_t* gcn, __gm__ uint8_t* cPrev,
                                                __gm__ uint8_t* cCur, __gm__ uint8_t* store,
                                                __gm__ uint8_t* w, __gm__ uint8_t* dg,
                                                __gm__ uint8_t* dh0, __gm__ uint8_t* dc0,
                                                __gm__ uint8_t* gcs, __gm__ uint8_t* co,
                                                uint32_t bSz, uint32_t hSz,
                                                uint32_t tSz, uint32_t mBlk, uint32_t wantCsGrad,
                                                uint32_t haveCo)
{
    const Layout L(bSz, hSz, tSz, mBlk);
    AscendC::InitSocState();

    /* ⚠ Ascend 950PR core-index convention, NOT the A2 one. On Ascend 950PR an AIV's GetBlockIdx() is ALREADY the flat
     * subcore index, so the A2 idiom blockIdx*subBlockNum + subBlockIdx yields {0,3,4,7,...} and
     * half the clusters silently process nothing measured on this part. */
    /* ⚠ ASCEND_IS_AIV expands to `constexpr(g_coreType == AscendC::AIV)`, so it is ONLY usable as
     * `if ASCEND_IS_AIV`. Writing `ASCEND_IS_AIV ? a : b` does not compile. */
    uint32_t cluster;
    if ASCEND_IS_AIV {
        cluster = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
    } else {
        cluster = AscendC::GetBlockIdx();
    }
    const uint32_t blockBase = cluster * mBlk;
    if (blockBase >= bSz) {
        return;   // no rows: this cluster shares no flag with any other, so leaving is safe
    }

    AscendC::GlobalTensor<float> gyGM, ghnGM, gcnGM, cPrevGM, cCurGM, storeGM, wGM, dgGM, dh0GM,
        dc0GM, gcsGM, coGM;
    gyGM.SetGlobalBuffer((__gm__ float*)gy);
    ghnGM.SetGlobalBuffer((__gm__ float*)ghn);
    gcnGM.SetGlobalBuffer((__gm__ float*)gcn);
    cPrevGM.SetGlobalBuffer((__gm__ float*)cPrev);
    cCurGM.SetGlobalBuffer((__gm__ float*)cCur);
    storeGM.SetGlobalBuffer((__gm__ float*)store);
    wGM.SetGlobalBuffer((__gm__ float*)w);
    dgGM.SetGlobalBuffer((__gm__ float*)dg);
    dh0GM.SetGlobalBuffer((__gm__ float*)dh0);
    dc0GM.SetGlobalBuffer((__gm__ float*)dc0);
    gcsGM.SetGlobalBuffer((__gm__ float*)gcs);
    coGM.SetGlobalBuffer((__gm__ float*)co);

    AscendC::LocalTensor<float> cUB(AscendC::TPosition::VECOUT, 0, L.rowsMax * L.n);

    if ASCEND_IS_AIC {
        CubeLoop(wGM, cUB, L);
    }
    if ASCEND_IS_AIV {
        VectorLoop(cUB, ch::DrainStripe(L.m, SPLIT, AscendC::GetSubBlockIdx()), blockBase, gyGM,
                   ghnGM, gcnGM, cPrevGM, cCurGM, storeGM, dgGM, dh0GM, dc0GM, gcsGM, coGM,
                   wantCsGrad, haveCo, L);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}


#endif   // BWD_LOOP_IMPL_H
