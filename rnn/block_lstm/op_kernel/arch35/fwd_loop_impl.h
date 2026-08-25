/* fwd_loop_impl.h -- device half of the persistent LSTM FORWARD sweep, the mirror of
 * bwd_loop_impl.h. Same shape of file for the same reason: `<<<>>>` is bisheng-only sugar that
 * needs kernel and launcher in ONE translation unit, so the kernel lives in a header and each
 * caller supplies its own host half.
 *
 * ⚠ Compile with -DENABLE_CV_COMM_VIA_SSBUF=1 -D__MIX_CORE_AIC_RATION__=2. They assert AIC:AIV==2,
 * i.e. they are part of BEING a __mix__(1,2) kernel, not a tuning knob. Without them the L0C->UB
 * drain silently no-ops AND CopyUbufToCbuf degrades to a GM round trip plus a cross-core RPC --
 * both of which read as "the fusion bought nothing", not as an error.
 *
 * WHY THIS EXISTS -- and it is the same argument as the backward's, run in the other direction.
 * -------------------------------------------------------------------------------------------
 * Measured device-time attribution of a whole fwd+bwd (T=32 B=64 I=128 H=128): the persistent
 * BACKWARD does more arithmetic than the forward and costs 176.7 us in ONE launch, while the
 * per-timestep forward costs ~248 us in 64 (an `addmm` plus a cell kernel per step). The only
 * structural difference between the two halves of that same profile is persistence.
 *
 * So: W_hh^T resident in L1 for the whole sequence, c and h resident in UB, and h_t drained
 * L0C->UB then fed back UB->L1 without ever reaching GM. `2T` launches become 1.
 *
 * ⚠ It is only LEGAL to do this because the recurrence is per-row independent: h_t[b] depends only
 * on h_{t-1}[b], and W_hh is read-only and shared. No cross-block barrier is ever needed -- which
 * matters -- ⚠ an earlier note here called `AscendC::SyncAll()` a measured no-op under a raw
 * <<<>>> launch, which was WRONG (corrected in ../references/rnn-launch-economics.md: it is a real
 * grid barrier, ~0.30 us). The conclusion stands for a different reason: any other partitioning
 * would need one PER TIMESTEP, so its cost would scale with T. Batch rows
 * are therefore the ONLY legal partitioning axis, exactly as in the backward.
 *
 * WHAT STAYS OUTSIDE, AND WHY
 * ---------------------------
 * The input projection `igates = x @ W_ih^T + b` is ONE GEMM over all T and is not part of the
 * recurrence; it stays a single aten call, and BOTH biases are folded into it by the caller so the
 * kernel never touches a bias (no BT, no bias tile).
 *
 * THE HISTORY BUFFERS ARE [T+1, B, H], AND THAT IS THE POINT OF THE SHAPE
 * ----------------------------------------------------------------------
 * Slot 0 holds h_0 / c_0 and slot t+1 holds h_t / c_t. The backward wants FOUR tensors --
 * y, h_prev, c_prev, c_cur -- and all four are then contiguous SLICES of these two:
 *     y = c_cur's sibling = hAll[1:]      h_prev = hAll[:-1]
 *     c_cur = cAll[1:]                    c_prev = cAll[:-1]
 * No `torch.stack`, no `cat`, no copy. In the profile this deletes the 22 us (T=32) / 85 us
 * (T=100) of `aclnnStack` outright -- a second saving, independent of the launch count.
 *
 * `co = tanh(c_t)` is a SEPARATE [T, B, H] output with no slot 0 -- there is no co_{-1} -- and it is
 * written only when `wantCo`. Together with the four gate planes in `store` and h/c above, that is
 * all seven of TF BlockLSTM's per-timestep outputs. It is opt-in because this extension's own LSTM
 * does not want it: the backward recomputes tanh(c_t), and whether READING it beats recomputing is
 * a separate measurement, not something to presume by making the store unconditional.
 *
 * SHAPE, AND WHY N IS TILED BY GATE (the transpose of the backward's reason)
 * -------------------------------------------------------------------------
 * The GEMM is h[B, H] @ W_hh^T[H, 4H]: M=B, K=H, N=4H. At fp32 L0B would need H*4H*4 = 256 KB
 * against a 64 KB cap, so N is tiled, and the natural tile is ONE GATE (N=H): four independent
 * [m,H] products, one per gate, each into its own L0C tile and drained to its own UB plane. That
 * is strictly cheaper than the backward's K tiling -- A is the SAME for all four gates, so
 * `SplitA` is issued ONCE per timestep rather than four times -- and it hands the vector half four
 * separate gate planes, which is exactly the layout the elementwise epilogue wants.
 *
 * ⚠ THE OPERAND IS W_hh TRANSPOSED, AND THE CALLER MATERIALISES IT. Gate g of `hgates = h @ W_hh^T`
 * needs B[k][n] = W_hh[g*H+n][k], i.e. a COLUMN range of [H, 4H]. `CopyInNd2Nz` cannot transpose,
 * and whether `SplitB` (which does transpose, L1-NZ -> L0B-ZN) would absorb it is exactly the kind
 * of layout guess that yields plausible wrong numbers, so it is not guessed here. One
 * `w_hh.t().contiguous()` per layer per forward is 4H^2 elements -- about 1.5% of the work of ONE
 * of the T steps it replaces.
 *
 * SYNC (the AIV leads, as in the backward)
 * ----------------------------------------
 *   AIV   feed h_{t-1} to L1 -> VecSignalCube -> VecWaitCube -> read 4 gate planes from UB
 *   AIC   CubeWaitVec -> SplitA once, SplitB/Mmad x4 -> drain L0C->UB x4 -> CubeSignalVec
 * Both AIVs must set the V2C flag (it is a barrier, not a counter) and the cube consumes it once.
 * A subcore owning no rows still rides every round.
 */
#ifndef FWD_LOOP_IMPL_H
#define FWD_LOOP_IMPL_H

#include "kernel_operator.h"
#include "cube_helper.h"
#include "vec_helper.h"
#include "sync_helper.h"
#include "fwd_layout.h"

/* Its own namespace, like gru::. bwd_loop_impl.h defines Layout / CubeLoop / VectorLoop too, with
 * different bodies; unqualified names would let the linker silently pick one.
 * ⚠ SPLIT / GATES / C0F / PickRowsPerBlock / Layout are in fwd_layout.h -- the host needs them. */
namespace fwd {

/* One [rows, H] plane of a gate-minor [rows, GATES*H] block in GM, and its inverse. Strided rather
 * than "load the whole [rows, 4H] then gather": the interleaved staging buffer would cost four
 * extra planes of UB in each direction, and the budget below has no room for eight. */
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

/* The L1 A-tile, [mBlk, H] NZ, compact -- so `rowsAligned` is its own aligned row count.
 * ⚠ H must be a multiple of C0F or the feedback's column blocks do not line up. */
__aicore__ inline ch::NzLayout ATileLayout(const Layout& L)
{
    return ch::NzLayout(L.m, L.hid, C0F, L.m);
}

/* ---------------------------------------------------------------------------------------------
 * Cube half
 * ------------------------------------------------------------------------------------------- */
__aicore__ inline void CubeLoop(AscendC::GlobalTensor<float> wtGM, const Layout& L)
{
    AscendC::LocalTensor<float> a1(AscendC::TPosition::A1, 0, L.aElems);
    AscendC::LocalTensor<float> a2(AscendC::TPosition::A2, 0, L.aElems);
    AscendC::LocalTensor<float> b2(AscendC::TPosition::B2, 0, L.bElems);

    /* Hoisted out of the timestep loop: W_hh^T reaches L1 once for the whole sequence. This is the
     * entire point of the kernel being persistent. Gate g is the column range [g*H, (g+1)*H) of
     * [H, 4H], so each tile is a compact [k=H, n=H] load carrying the parent's row stride. */
    for (uint32_t g = 0; g < GATES; ++g) {
        AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.bOff[g], L.bElems);
        ch::CopyInNd2Nz<float>(b1, wtGM[g * L.hid], L.hid, L.n, GATES * L.hid, L.hid);
    }
    sh::WaitMte2ToMte1();

    for (uint32_t s = 0; s < L.steps; ++s) {
        sh::CubeWaitVec();   // h_{t-1} has landed in L1 (and the AIVs are done reading the drain)

        /* ONCE, not per gate: all four gates share the same A. This is the whole asymmetry with the
         * backward, where A differs per K chunk and SplitA runs four times. */
        ch::SplitA<float>(a2, a1, L.m, L.hid);

        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<float> b1(AscendC::TPosition::B1, L.bOff[g], L.bElems);
            AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, L.cOff[g], L.cElems);
            ch::SplitB<float>(b2, b1, L.hid, L.n);
            sh::WaitMte1ToM();
            ch::MmadPlain(c, a2, b2, L.m, L.n, L.hid);
            /* ⚠ The next gate reuses L0B, so its MTE1 load must not overtake this Mmad's reads.
             * Without this the last gate silently wins parts of the earlier ones. */
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        sh::WaitMToFix();
        for (uint32_t g = 0; g < GATES; ++g) {
            AscendC::LocalTensor<float> c(AscendC::TPosition::CO1, L.cOff[g], L.cElems);
            AscendC::LocalTensor<float> cUB(AscendC::TPosition::VECOUT, L.cub[g], L.plane);
            ch::DrainToUB(cUB, c, L.m, L.n, SPLIT);
        }
        sh::CubeSignalVec();
    }
}

/* ---------------------------------------------------------------------------------------------
 * Vector half. Gate order is PyTorch's i, f, g, o; `store` holds them POST-activation, which is
 * exactly what bwd_loop_impl.h reads back.
 * ------------------------------------------------------------------------------------------- */
__aicore__ inline void VectorLoop(const ch::RowStripe& stripe, uint32_t blockBase,
                                  AscendC::GlobalTensor<float> igGM, AscendC::GlobalTensor<float> h0GM,
                                  AscendC::GlobalTensor<float> c0GM, AscendC::GlobalTensor<float> hAllGM,
                                  AscendC::GlobalTensor<float> cAllGM, AscendC::GlobalTensor<float> storeGM,
                                  AscendC::GlobalTensor<float> coGM, uint32_t wantCo, const Layout& L,
                                  AscendC::GlobalTensor<float> wciGM, AscendC::GlobalTensor<float> wcfGM,
                                  AscendC::GlobalTensor<float> wcoGM,
                                  float forgetBias, float cellClip, uint32_t usePeephole,
                                  uint32_t gateOrder)
{
    AscendC::LocalTensor<float> gi(AscendC::TPosition::VECCALC, L.gi, L.plane);
    AscendC::LocalTensor<float> gf(AscendC::TPosition::VECCALC, L.gf, L.plane);
    AscendC::LocalTensor<float> gg(AscendC::TPosition::VECCALC, L.gg, L.plane);
    AscendC::LocalTensor<float> go(AscendC::TPosition::VECCALC, L.go, L.plane);
    AscendC::LocalTensor<float> cc(AscendC::TPosition::VECCALC, L.cc, L.plane);
    AscendC::LocalTensor<float> hh(AscendC::TPosition::VECCALC, L.hh, L.plane);
    AscendC::LocalTensor<float> co(AscendC::TPosition::VECCALC, L.co, L.plane);
    AscendC::LocalTensor<float> t1(AscendC::TPosition::VECCALC, L.t1, L.plane);
    AscendC::LocalTensor<float> t2(AscendC::TPosition::VECCALC, L.t2, L.plane);
    AscendC::LocalTensor<float> t3(AscendC::TPosition::VECCALC, L.t3, L.plane);
    AscendC::LocalTensor<float> t4(AscendC::TPosition::VECCALC, L.t4, L.plane);
    AscendC::LocalTensor<uint8_t> msk(AscendC::TPosition::VECCALC, L.msk, L.plane);
    AscendC::LocalTensor<float> a1(AscendC::TPosition::A1, 0, L.aElems);

    const uint32_t work = stripe.count * L.hid;
    const uint32_t gRow = blockBase + stripe.base;    // GLOBAL row this AIV starts at
    const uint32_t rowOff = gRow * L.hid;
    const ch::NzLayout aLay = ATileLayout(L);

    AscendC::LocalTensor<float> wciUB(AscendC::TPosition::VECCALC, L.wci, L.hid);
    AscendC::LocalTensor<float> wcfUB(AscendC::TPosition::VECCALC, L.wcf, L.hid);
    AscendC::LocalTensor<float> wcoUB(AscendC::TPosition::VECCALC, L.wco, L.hid);

    /* ⚠ A subcore that owns no rows still has to ride EVERY round: the V2C flag is a barrier and
     * needs both subcores, or the cube waits forever -- measured: a subcore that skips the barrier stalls its partner. */
    if (stripe.count == 0) {
        for (uint32_t s = 0; s < L.steps; ++s) {
            sh::VecSignalCube();
            sh::VecWaitCube();
        }
        return;
    }

    // h and c are seeded once and then carried in UB for the whole sweep -- no GM round trip.
    AscendC::DataCopy(hh, h0GM[rowOff], work);
    AscendC::DataCopy(cc, c0GM[rowOff], work);
    if (usePeephole) {
        AscendC::DataCopy(wciUB, wciGM, L.hid);
        AscendC::DataCopy(wcfUB, wcfGM, L.hid);
        AscendC::DataCopy(wcoUB, wcoGM, L.hid);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    /* Slot 0 of the [T+1, B, H] histories IS h_0 / c_0. Writing it here is what lets the caller
     * take h_prev / c_prev as `[:-1]` and y / c_cur as `[1:]` -- views, not copies. */
    AscendC::DataCopy(hAllGM[rowOff], hh, work);
    AscendC::DataCopy(cAllGM[rowOff], cc, work);
    /* The SAME stripe the drain will hand back -- L1 has no write arbitration, so that identity is
     * the only thing keeping the two AIVs off each other's bytes (ch::RowStripe). */
    vh::FeedbackToL1<float>(a1, hh, aLay, L.hid, 0, stripe);
    AscendC::PipeBarrier<PIPE_ALL>();

    for (uint32_t t = 0; t < L.steps; ++t) {
        sh::VecSignalCube();
        sh::VecWaitCube();
        AscendC::PipeBarrier<PIPE_ALL>();

        const uint32_t sOff = (t * L.mAll + gRow) * GATES * L.hid;   // igates / store, step t
        const uint32_t oOff = ((t + 1) * L.mAll + gRow) * L.hid;     // history slot t+1
        const uint32_t cOff = (t * L.mAll + gRow) * L.hid;           // co is [T,B,H]: no slot 0

        AscendC::LocalTensor<float> u0(AscendC::TPosition::VECOUT, L.cub[0], L.plane);
        AscendC::LocalTensor<float> u1(AscendC::TPosition::VECOUT, L.cub[1], L.plane);
        AscendC::LocalTensor<float> u2(AscendC::TPosition::VECOUT, L.cub[2], L.plane);
        AscendC::LocalTensor<float> u3(AscendC::TPosition::VECOUT, L.cub[3], L.plane);
        AscendC::DataCopy(gi, u0, work);
        AscendC::DataCopy(go, u3, work);
        if (gateOrder == 1) {
            // ICFO (V1): plane 1 = g(ci), plane 2 = f
            AscendC::DataCopy(gg, u1, work);
            AscendC::DataCopy(gf, u2, work);
            LoadGatePlane(t1, igGM[sOff], stripe.count, L.hid, 0);
            LoadGatePlane(t3, igGM[sOff], stripe.count, L.hid, 1);
            LoadGatePlane(t2, igGM[sOff], stripe.count, L.hid, 2);
            LoadGatePlane(t4, igGM[sOff], stripe.count, L.hid, 3);
        } else {
            // IFCO (V2): plane 1 = f, plane 2 = g(ci)
            AscendC::DataCopy(gf, u1, work);
            AscendC::DataCopy(gg, u2, work);
            LoadGatePlane(t1, igGM[sOff], stripe.count, L.hid, 0);
            LoadGatePlane(t2, igGM[sOff], stripe.count, L.hid, 1);
            LoadGatePlane(t3, igGM[sOff], stripe.count, L.hid, 2);
            LoadGatePlane(t4, igGM[sOff], stripe.count, L.hid, 3);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Add(gi, gi, t1, work);
        AscendC::Add(gf, gf, t2, work);
        AscendC::Add(gg, gg, t3, work);
        AscendC::Add(go, go, t4, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        vh::LstmGatesFull(gi, gf, gg, go, cc, hh, co, wciUB, wcfUB, wcoUB,
                          forgetBias, cellClip, usePeephole, t1, t2, t3, msk, work);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::DataCopy(hAllGM[oOff], hh, work);
        AscendC::DataCopy(cAllGM[oOff], cc, work);
        StoreGatePlane(storeGM[sOff], gi, stripe.count, L.hid, 0);
        StoreGatePlane(storeGM[sOff], gf, stripe.count, L.hid, 1);
        StoreGatePlane(storeGM[sOff], gg, stripe.count, L.hid, 2);
        StoreGatePlane(storeGM[sOff], go, stripe.count, L.hid, 3);
        /* ⚠ OPT-IN, and the branch is the point. `co` is TF BlockLSTM's seventh output and this
         * extension's own LSTM does not want it -- paying an unconditional [rows,H] store per step
         * for a plane one caller uses is the sort of cost that should be asked for. The scalar
         * branch is free next to the store it guards. */
        if (wantCo != 0) {
            AscendC::DataCopy(coGM[cOff], co, work);
        }

        /* h_t for the NEXT round's cube. On the last round nobody consumes it, which is harmless.
         * It rides the same MTE3 pipe as VecSignalCube, so program order is the ordering. */
        vh::FeedbackToL1<float>(a1, hh, aLay, L.hid, 0, stripe);
    }
}

}   // namespace fwd

/* ------------------------------------------------------------------------------------------- */

/* ⚠ THE STANDALONE ENTRY IS OPTIONAL, AND THAT IS NOT TIDINESS. This header is included both by
 * `ops/a5rnn_fwd_loop.asc` (which launches this entry) and, through `aclnn/op_kernel/
 * block_lstm_v2.cpp`, by `ops/a5rnn_blv2.asc` (which launches the BlockLstmV2 entry and only wants
 * fwd::CubeLoop / fwd::VectorLoop). Two TUs in one .so both defining a `__global__` is a hard
 * `multiple definition` link error -- the good kind, but it has to be resolved somewhere. */
#ifndef FWD_LOOP_NO_ENTRY
__global__ __mix__(1, 2) void lstm_fwd_loop_raw(__gm__ uint8_t* ig, __gm__ uint8_t* wt,
                                                __gm__ uint8_t* h0, __gm__ uint8_t* c0,
                                                __gm__ uint8_t* hAll, __gm__ uint8_t* cAll,
                                                __gm__ uint8_t* store, __gm__ uint8_t* co,
                                                uint32_t bSz, uint32_t hSz, uint32_t tSz,
                                                uint32_t mBlk, uint32_t wantCo)
{
    const fwd::Layout L(bSz, hSz, tSz, mBlk);
    AscendC::InitSocState();

    /* ⚠ Ascend 950PR core-index convention, NOT the A2 one. On Ascend 950PR an AIV's GetBlockIdx() is ALREADY the flat
     * subcore index, so the A2 idiom blockIdx*subBlockNum + subBlockIdx yields {0,3,4,7,...} and
     * half the clusters silently process nothing measured on this part.
     * ⚠ ASCEND_IS_AIV expands to `constexpr(g_coreType == AscendC::AIV)`, so it is ONLY usable as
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

    AscendC::GlobalTensor<float> igGM, wtGM, h0GM, c0GM, hAllGM, cAllGM, storeGM, coGM;
    igGM.SetGlobalBuffer((__gm__ float*)ig);
    wtGM.SetGlobalBuffer((__gm__ float*)wt);
    h0GM.SetGlobalBuffer((__gm__ float*)h0);
    c0GM.SetGlobalBuffer((__gm__ float*)c0);
    hAllGM.SetGlobalBuffer((__gm__ float*)hAll);
    cAllGM.SetGlobalBuffer((__gm__ float*)cAll);
    storeGM.SetGlobalBuffer((__gm__ float*)store);
    coGM.SetGlobalBuffer((__gm__ float*)co);

    if ASCEND_IS_AIC {
        fwd::CubeLoop(wtGM, L);
    }
    if ASCEND_IS_AIV {
        fwd::VectorLoop(ch::DrainStripe(L.m, fwd::SPLIT, AscendC::GetSubBlockIdx()), blockBase,
                        igGM, h0GM, c0GM, hAllGM, cAllGM, storeGM, coGM, wantCo, L,
                        coGM, coGM, coGM, 0.0f, 0.0f, 0, 0);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}
#endif   // FWD_LOOP_NO_ENTRY

#endif   // FWD_LOOP_IMPL_H
