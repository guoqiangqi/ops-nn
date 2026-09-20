/* proj_impl.h -- full-shape single-step LSTMBlockCell cube projection.
 *
 *     gates = [x, h_prev] @ w + b     for the rows THIS cluster owns
 *
 * ONE GEMM, tiled on every axis (see fwd_layout.h):
 *   M  mThis rows of this cluster (ragged tail cluster included; M is free)
 *   N  nTiles x nBlk columns; the cube emits (nTile j, gate g) PAIRS, gate
 *      block g of w at columns [g*H + j*nBlk, +n). The LAST N-tile's ragged
 *      n loads with dValue = n (EXACT, no GM overread): the NZ image's last
 *      column block carries stale lanes, which land in OUTPUT pad columns --
 *      column-isolated garbage that the drain (padded to nPad) and the AIV
 *      (which stores only n real columns) never let reach GM.
 *   K  TWO segments: x over [0, I) and h_prev over [0, H). Loading each
 *      segment's A operand as its own tile removes the old "I % C0 == 0"
 *      constraint (no shared A-tile column blocks). Each segment blocks into
 *      kChunk pieces with a ragged tail (K is free: mp.k is honoured exactly).
 *
 * ⚠⚠ PARTITIONED ON BATCH ROWS. Each cluster projects exactly the rows it will
 * then activate, so the vector side never reads another cluster's bytes.
 *
 * ⚠ BIAS RIDES THE BIAS TABLE, NOT A VECTOR ADD. The BT broadcasts one row
 * over all M rows in hardware. The bias comes from the AIV's fp32 padded
 * workspace ([4, CeilAlign(H,16)], see the kernel entry): every (g, j) slice
 * [g*Hpad + j*nBlk, +nPad) is 32B-aligned by construction, so the AIC never
 * does a ragged GM read.
 *
 * ⚠ RING PROTOCOL (sync_helper.h): the cube drains pair p into VECOUT plane
 * p%7, signals ready(p), and before draining pair p >= 7 waits consumed(p-7).
 * It may run at most 7 pairs ahead of the AIVs. The closing loop drains the
 * last 7 consumed flags so no flag leaks into the next launch.
 *
 * A-tile traffic note: the A tile is re-read once per (group, k-block). With
 * slots == 4 a group is exactly one nTile's four gates, so A traffic is
 * mThis*K per nTile -- the structural cost of N-tiling, and it is small next
 * to the GEMM itself. slots drops to 2/1 only when L0C cannot hold four
 * accumulators, which the tile search avoids when it can.
 */
#ifndef PROJ_IMPL_H
#define PROJ_IMPL_H

#include "kernel_operator.h"
#include "cube_helper.h"
#include "sync_helper.h"
#include "../fwd_layout.h"

namespace proj {

/* Cube half. xGM [B, I]; h0GM [B, H]; wGM [I+H, 4H]; wsGM: fp32 padded bias
 * [4, CeilAlign(H, 16)]. blockBase = cluster * mBlk; mThis = this cluster's
 * row count (ragged on the last cluster). */
template <typename T = float>
__aicore__ inline void CubeProject(AscendC::GlobalTensor<T> xGM,
                                   AscendC::GlobalTensor<T> h0GM,
                                   AscendC::GlobalTensor<T> wGM,
                                   AscendC::GlobalTensor<float> wsGM,
                                   uint32_t blockBase, uint32_t mThis,
                                   const fwd::Layout<T>& L)
{
    const uint32_t c0T = ch::C0<T>();
    const uint32_t gw = fwd::GATES * L.hid;                 // w row stride, elements
    const uint32_t Hpad = fwd::NPad(L.hid);
    const uint32_t pairs = L.nTiles * fwd::GATES;

    /* L1 staging: A tile (reloaded per k-block), B tile (reloaded per
     * k-block/pair), bias staging (reloaded per pair at the first k-block). */
    AscendC::LocalTensor<T> a1(AscendC::TPosition::A1, 0, L.aElems);
    AscendC::LocalTensor<T> b1(AscendC::TPosition::B1, L.bOff, L.bElems);
    AscendC::LocalTensor<float> bl1(AscendC::TPosition::B1, L.biasOff, L.btSlotElems);
    /* L0: one A/B tile (ping-pong-free, barrier-disciplined), `slots` L0C
     * accumulators and `slots` BT tables. */
    AscendC::LocalTensor<T> a2(AscendC::TPosition::A2, 0, L.aElems);
    AscendC::LocalTensor<T> b2(AscendC::TPosition::B2, 0, L.bElems);
    AscendC::LocalTensor<float> bt[4] = {
        AscendC::LocalTensor<float>(AscendC::TPosition::C2, 0u * L.btSlotBytes, L.btSlotElems),
        AscendC::LocalTensor<float>(AscendC::TPosition::C2, 1u * L.btSlotBytes, L.btSlotElems),
        AscendC::LocalTensor<float>(AscendC::TPosition::C2, 2u * L.btSlotBytes, L.btSlotElems),
        AscendC::LocalTensor<float>(AscendC::TPosition::C2, 3u * L.btSlotBytes, L.btSlotElems),
    };
    AscendC::LocalTensor<float> c[4] = {
        AscendC::LocalTensor<float>(AscendC::TPosition::CO1, 0u * L.cSlotElems * sizeof(float), L.cSlotElems),
        AscendC::LocalTensor<float>(AscendC::TPosition::CO1, 1u * L.cSlotElems * sizeof(float), L.cSlotElems),
        AscendC::LocalTensor<float>(AscendC::TPosition::CO1, 2u * L.cSlotElems * sizeof(float), L.cSlotElems),
        AscendC::LocalTensor<float>(AscendC::TPosition::CO1, 3u * L.cSlotElems * sizeof(float), L.cSlotElems),
    };
    /* VECOUT ring planes. */
    AscendC::LocalTensor<float> ring[fwd::RING];
    for (uint32_t r = 0; r < fwd::RING; ++r) {
        ring[r] = AscendC::LocalTensor<float>(AscendC::TPosition::VECOUT, L.ringOff[r], L.planeElems);
    }

    /* Segment table: [0, I) reads x, [I, I+H) reads h_prev; the B operand is
     * w's rows [segBase, segBase + segLen) for the pair's gate column block. */
    const uint32_t segLen[2] = { L.inSize, L.hid };
    const uint32_t wSegBase[2] = { 0, L.inSize };

    for (uint32_t grp = 0; grp < pairs; grp += L.slots) {
        const uint32_t grpSize = (L.slots < pairs - grp) ? L.slots : (pairs - grp);

        for (uint32_t seg = 0; seg < 2; ++seg) {
            const uint32_t kBlocks = ch::CeilDiv(segLen[seg], L.kChunk);
            const uint32_t aRowStride = segLen[seg];        // x row stride I, h row stride H
            for (uint32_t kb = 0; kb < kBlocks; ++kb) {
                const uint32_t k0 = kb * L.kChunk;
                const uint32_t actualK = (L.kChunk < segLen[seg] - k0) ? L.kChunk : (segLen[seg] - k0);

                /* --- A tile [mThis, actualK] from this segment's operand --- */
                if (seg == 0) {
                    ch::CopyInNd2Nz<T>(a1, xGM[blockBase * L.inSize + k0], mThis, actualK, aRowStride, mThis);
                } else {
                    ch::CopyInNd2Nz<T>(a1, h0GM[blockBase * L.hid + k0], mThis, actualK, aRowStride, mThis);
                }
                sh::WaitMte2ToMte1();
                const ch::NzLayout aLay(mThis, actualK, c0T, mThis);
                ch::SplitA<T>(a2, a1, aLay, actualK);
                sh::WaitMte1ToM();
                /* a1 (L1) WAR: the NEXT k-block's CopyIn(a1) rides MTE2 and
                 * must not overwrite a1 before this SplitA (MTE1) retires. */
                sh::PipeWait<AscendC::HardEvent::MTE1_MTE2>();

                /* --- Bias preload: ALL grpSize slots UPFRONT (was per-pair
                 * inside the loop). bl1 is reused per slot -- the MTE1->MTE2
                 * fence between slots retires each LoadBiasToBT before the
                 * next CopyInFlat may overwrite bl1. */
                if (seg == 0 && kb == 0) {
                    for (uint32_t s = 0; s < grpSize; ++s) {
                        const uint32_t p = grp + s;
                        const uint32_t j = p / fwd::GATES;
                        const uint32_t g = p % fwd::GATES;
                        const uint32_t n = (L.nBlk < L.hid - j * L.nBlk) ? L.nBlk : (L.hid - j * L.nBlk);
                        const uint32_t nPad = fwd::NPad(n);
                        ch::CopyInFlat<float>(bl1, wsGM[g * Hpad + j * L.nBlk], nPad);
                        sh::WaitMte2ToMte1();
                        ch::LoadBiasToBT(bt[s], bl1, nPad);
                        sh::PipeWait<AscendC::HardEvent::MTE1_MTE2>();
                    }
                }

                /* --- B-tile preload (pair 0 of this group) --- */
                {
                    const uint32_t p = grp;
                    const uint32_t j = p / fwd::GATES;
                    const uint32_t g = p % fwd::GATES;
                    const uint32_t n = (L.nBlk < L.hid - j * L.nBlk) ? L.nBlk : (L.hid - j * L.nBlk);
                    const uint32_t wOff = (wSegBase[seg] + k0) * gw + g * L.hid + j * L.nBlk;
                    ch::CopyInNd2Nz<T>(b1, wGM[wOff], actualK, n, gw, L.kChunk);
                    sh::WaitMte2ToMte1();
                    ch::SplitB<T>(b2, b1, actualK, n, L.kChunk);
                    sh::WaitMte1ToM();
                    /* ⚠⚠ MANDATORY (the bug of the first pipelined attempt):
                     * the FIRST prefetch below rides MTE2 and would otherwise
                     * overwrite b1 while this SplitB still reads it -- every
                     * CopyIn(b1) in the MTE2 queue must sit behind an
                     * MTE1->MTE2 wait whose set follows the SplitB that frees
                     * b1 (this fence for B_1, each tail fence for B_{s+2}). */
                    sh::PipeWait<AscendC::HardEvent::MTE1_MTE2>();
                }

                /* --- Software-pipelined pairs: pair s+1's GM->L1 B copy (MTE2)
                 * is issued BEFORE pair s's Mmad, overlapping M-pipe compute.
                 * Cross-pipe hazards fenced precisely (NO PipeBarrier<PIPE_ALL>):
                 *   M->MTE1    b2/a2 in L0: Mmad reads, next SplitB/SplitA writes
                 *   MTE1->MTE2 b1/a1 in L1: SplitB/SplitA reads, next CopyIn
                 * Numerically identical: same Mmads, same order, same operands. */
                for (uint32_t s = 0; s < grpSize; ++s) {
                    const uint32_t p = grp + s;
                    const uint32_t j = p / fwd::GATES;
                    const uint32_t g = p % fwd::GATES;
                    const uint32_t n = (L.nBlk < L.hid - j * L.nBlk) ? L.nBlk : (L.hid - j * L.nBlk);
                    uint32_t nNext = 0;
                    if (s + 1 < grpSize) {
                        const uint32_t pN = p + 1;
                        const uint32_t jN = pN / fwd::GATES;
                        const uint32_t gN = pN % fwd::GATES;
                        nNext = (L.nBlk < L.hid - jN * L.nBlk) ? L.nBlk : (L.hid - jN * L.nBlk);
                        const uint32_t wOffN = (wSegBase[seg] + k0) * gw + gN * L.hid + jN * L.nBlk;
                        ch::CopyInNd2Nz<T>(b1, wGM[wOffN], actualK, nNext, gw, L.kChunk);   /* prefetch */
                    }
                    if (seg == 0 && kb == 0) {
                        ch::MmadBias(c[s], a2, b2, bt[s], mThis, n, actualK);
                    } else {
                        ch::MmadAccum(c[s], a2, b2, mThis, n, actualK);
                    }
                    sh::PipeWait<AscendC::HardEvent::M_MTE1>();      /* b2 rewritable */
                    if (s + 1 < grpSize) {
                        sh::WaitMte2ToMte1();                        /* prefetch landed */
                        ch::SplitB<T>(b2, b1, actualK, nNext, L.kChunk);
                        sh::WaitMte1ToM();                           /* b2 = B_{s+1} */
                        sh::PipeWait<AscendC::HardEvent::MTE1_MTE2>();   /* b1 free */
                    }
                }
            }
        }

        /* --- drain the group's accumulators into the ring --- */
        /* ⚠ ONE M->FIX fence per GROUP, never one per pair. The CUBE pipe is
         * in-order, so this single SetFlag (queued after the group's LAST Mmad)
         * rises only once every Mmad of every slot has completed -- exactly the
         * ordering every drain of the group needs. The per-pair form this
         * replaces issued grpSize (up to 4) back-to-back
         * SetFlag<HardEvent::M_FIX>(EVENT_ID0) with NOTHING between them on the
         * M pipe while the FIX pipe was still chewing the previous Fixpipe
         * transfer: a same-(HardEvent,eventID) set-set-wait-wait sequence --
         * documented UB that deadlocks when a set lands on the still-armed flag
         * and the later WAIT_FLAG spins forever (the ~5% intermittent
         * AIC/VEC busy-spin hang on real 3510; npusim's idealized flag timing
         * retires each wait ~2 cycles after its set and never shows it). V2
         * used exactly this single-fence form and was stable. */
        sh::WaitMToFix();
        for (uint32_t s = 0; s < grpSize; ++s) {
            const uint32_t p = grp + s;
            const uint32_t j = p / fwd::GATES;
            const uint32_t n = (L.nBlk < L.hid - j * L.nBlk) ? L.nBlk : (L.hid - j * L.nBlk);
            const uint32_t nPad = fwd::NPad(n);
            if (p >= fwd::RING) {
                sh::CubeWaitVecPair(p - fwd::RING);   // plane p%7 reused: AIV copied pair p-7
            }
            ch::DrainToUB(ring[p % fwd::RING], c[s], mThis, nPad, fwd::SPLIT);
            /* R2-05 (experiment A): fire THIS pair's ready set right after its
             * drain, on the SAME FIX queue -- queue order makes the set land
             * after the drain it announces (ltMatmul per-tile wait-first /
             * set-last form). Replaces the group form (drain all -> PIPE_ALL
             * -> grpSize*2 back-to-back sets); the batch set storm is the
             * hardest delivery pattern for mode-4 flags (CODE_REVIEW_SYNC
             * F-03). No new wait point, no FIX_M gating. */
            sh::CubeSignalVecPair(p);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    /* ⚠ FLAG HYGIENE: drain the last RING consumed flags (set by the AIVs,
     * never waited above) so no set-but-unwaited flag leaks into the next
     * launch -- a stale set would make the next launch's wait return
     * immediately and break its ring protocol. */
    {
        const uint32_t first = (pairs > fwd::RING) ? (pairs - fwd::RING) : 0;
        for (uint32_t p = first; p < pairs; ++p) {
            sh::CubeWaitVecPair(p);
        }
    }
}

/* ---------------------------------------------------------------------------------------------
 * CubeProjectKS -- the K-split PHASE-A cube half.
 *
 * Cluster (mIdx = blockIdx/SK, kIdx = blockIdx%SK) computes, for one round of
 * its strip and every (nTile, gate) pair, the partial sums of the K segments
 * s ≡ kIdx (mod SK) -- TRUE multi-core K-split: with SK >= 2 the segments of
 * one output tile are computed on DIFFERENT AIC cores. Each partial
 * accumulates in this core's own L0C (fp32, kChunk-blocked exactly like the
 * production loop), then drains as an fp32 [mThis, nPad] plane straight to the
 * GM workspace via the ops-nn stream-K L0C->GM fixpipe (ch::DrainToGM). No
 * ring, no per-pair flags: the whole phase ends with ONE done-flag
 * (sh::CubeSignalKsDone) and the AIVs merge after a grid-wide SyncAll.
 *
 * Segment table: segment s covers concat-K [s*W, min((s+1)*W, K)); a segment
 * may straddle the x/h operand boundary at k == I and is walked as operand
 * sub-ranges, each kChunk-blocked with a ragged tail (K stays hardware-free).
 *
 * ⚠ BIAS EXACTLY ONCE per pair: only the cluster that owns segment 0
 * (kIdx == 0) BT-seeds its first k-block (MmadBias); every other
 * segment/cluster opens with MmadPlain. The AIV merge therefore sees the bias
 * in exactly one partial (s == 0).
 * ------------------------------------------------------------------------------------------- */
template <typename T = float>
__aicore__ inline void CubeProjectKS(AscendC::GlobalTensor<T> xGM,
                                     AscendC::GlobalTensor<T> h0GM,
                                     AscendC::GlobalTensor<T> wGM,
                                     AscendC::GlobalTensor<float> wsGM,
                                     AscendC::GlobalTensor<float> partGM,
                                     uint32_t mIdx, uint32_t kIdx, uint32_t round,
                                     uint32_t blockBase, uint32_t mThis,
                                     const fwd::Layout<T>& L, uint32_t sk, uint32_t S, uint32_t W,
                                     uint32_t roundsPerStrip)
{
    const uint32_t c0T = ch::C0<T>();
    const uint32_t gw = fwd::GATES * L.hid;                 // w row stride, elements
    const uint32_t Hpad = fwd::NPad(L.hid);
    const uint32_t pairs = L.nTiles * fwd::GATES;
    const uint32_t K = L.inSize + L.hid;

    /* Same on-chip staging as the production loop (one A/B tile, `slots` L0C
     * accumulators + BT tables); the VECOUT ring is NOT used in KS mode. */
    AscendC::LocalTensor<T> a1(AscendC::TPosition::A1, 0, L.aElems);
    AscendC::LocalTensor<T> b1(AscendC::TPosition::B1, L.bOff, L.bElems);
    AscendC::LocalTensor<float> bl1(AscendC::TPosition::B1, L.biasOff, L.btSlotElems);
    AscendC::LocalTensor<T> a2(AscendC::TPosition::A2, 0, L.aElems);
    AscendC::LocalTensor<T> b2(AscendC::TPosition::B2, 0, L.bElems);
    AscendC::LocalTensor<float> bt[4] = {
        AscendC::LocalTensor<float>(AscendC::TPosition::C2, 0u * L.btSlotBytes, L.btSlotElems),
        AscendC::LocalTensor<float>(AscendC::TPosition::C2, 1u * L.btSlotBytes, L.btSlotElems),
        AscendC::LocalTensor<float>(AscendC::TPosition::C2, 2u * L.btSlotBytes, L.btSlotElems),
        AscendC::LocalTensor<float>(AscendC::TPosition::C2, 3u * L.btSlotBytes, L.btSlotElems),
    };
    AscendC::LocalTensor<float> c[4] = {
        AscendC::LocalTensor<float>(AscendC::TPosition::CO1, 0u * L.cSlotElems * sizeof(float), L.cSlotElems),
        AscendC::LocalTensor<float>(AscendC::TPosition::CO1, 1u * L.cSlotElems * sizeof(float), L.cSlotElems),
        AscendC::LocalTensor<float>(AscendC::TPosition::CO1, 2u * L.cSlotElems * sizeof(float), L.cSlotElems),
        AscendC::LocalTensor<float>(AscendC::TPosition::CO1, 3u * L.cSlotElems * sizeof(float), L.cSlotElems),
    };

    for (uint32_t grp = 0; grp < pairs; grp += L.slots) {
        const uint32_t grpSize = (L.slots < pairs - grp) ? L.slots : (pairs - grp);

        /* This cluster's segments of the group, in K order (s = kIdx, kIdx+SK,
         * ...). The L0C slots are recycled once per (group, segment) with the
         * production loop's fence->drain->PIPE_ALL discipline. */
        for (uint32_t seg = kIdx; seg < S; seg += sk) {
            const uint32_t k0 = seg * W;
            const uint32_t k1 = (k0 + W < K) ? (k0 + W) : K;

            for (uint32_t a = k0; a < k1;) {
                /* operand sub-range [a, segEnd): x while a < I, then h; w's
                 * row index is the concat k (x rows [0,I), h rows [I,I+H)). */
                const bool isX = (a < L.inSize);
                const uint32_t segEnd = isX ? ((k1 < L.inSize) ? k1 : L.inSize) : k1;
                const uint32_t rowCount = segEnd - a;
                const uint32_t rowStride = isX ? L.inSize : L.hid;

                for (uint32_t kk = 0; kk < rowCount; kk += L.kChunk) {
                    const uint32_t ak = a + kk;                       // concat k of this block
                    const uint32_t actualK = (L.kChunk < rowCount - kk) ? L.kChunk : (rowCount - kk);
                    const bool firstKb = (ak == k0);                  // segment's first k-block

                    /* --- A tile [mThis, actualK] from this operand --- */
                    if (isX) {
                        ch::CopyInNd2Nz<T>(a1, xGM[blockBase * L.inSize + ak], mThis, actualK, rowStride, mThis);
                    } else {
                        ch::CopyInNd2Nz<T>(a1, h0GM[blockBase * L.hid + (ak - L.inSize)],
                                           mThis, actualK, rowStride, mThis);
                    }
                    sh::WaitMte2ToMte1();
                    const ch::NzLayout aLay(mThis, actualK, c0T, mThis);
                    ch::SplitA<T>(a2, a1, aLay, actualK);
                    sh::WaitMte1ToM();
                    /* a1 (L1) WAR -- same fence as the production loop. */
                    sh::PipeWait<AscendC::HardEvent::MTE1_MTE2>();

                    /* --- Bias preload: ALL grpSize slots UPFRONT (segment-0
                     * owner's first k-block only) -- same form as production. */
                    if (firstKb && kIdx == 0 && seg == 0) {
                        for (uint32_t s = 0; s < grpSize; ++s) {
                            const uint32_t p = grp + s;
                            const uint32_t j = p / fwd::GATES;
                            const uint32_t g = p % fwd::GATES;
                            const uint32_t n = (L.nBlk < L.hid - j * L.nBlk) ? L.nBlk : (L.hid - j * L.nBlk);
                            const uint32_t nPad = fwd::NPad(n);
                            ch::CopyInFlat<float>(bl1, wsGM[g * Hpad + j * L.nBlk], nPad);
                            sh::WaitMte2ToMte1();
                            ch::LoadBiasToBT(bt[s], bl1, nPad);
                            sh::PipeWait<AscendC::HardEvent::MTE1_MTE2>();
                        }
                    }

                    /* --- B-tile preload (pair 0 of this group) --- */
                    {
                        const uint32_t p = grp;
                        const uint32_t j = p / fwd::GATES;
                        const uint32_t g = p % fwd::GATES;
                        const uint32_t n = (L.nBlk < L.hid - j * L.nBlk) ? L.nBlk : (L.hid - j * L.nBlk);
                        const uint32_t wOff = ak * gw + g * L.hid + j * L.nBlk;
                        ch::CopyInNd2Nz<T>(b1, wGM[wOff], actualK, n, gw, L.kChunk);
                        sh::WaitMte2ToMte1();
                        ch::SplitB<T>(b2, b1, actualK, n, L.kChunk);
                        sh::WaitMte1ToM();
                        /* ⚠⚠ MANDATORY b1 gate for the FIRST prefetch (see the
                         * production loop's note). */
                        sh::PipeWait<AscendC::HardEvent::MTE1_MTE2>();
                    }

                    /* --- Software-pipelined pairs (same hazard table as the
                     * production loop; numerically identical). --- */
                    for (uint32_t s = 0; s < grpSize; ++s) {
                        const uint32_t p = grp + s;
                        const uint32_t j = p / fwd::GATES;
                        const uint32_t g = p % fwd::GATES;
                        const uint32_t n = (L.nBlk < L.hid - j * L.nBlk) ? L.nBlk : (L.hid - j * L.nBlk);
                        uint32_t nNext = 0;
                        if (s + 1 < grpSize) {
                            const uint32_t pN = p + 1;
                            const uint32_t jN = pN / fwd::GATES;
                            const uint32_t gN = pN % fwd::GATES;
                            nNext = (L.nBlk < L.hid - jN * L.nBlk) ? L.nBlk : (L.hid - jN * L.nBlk);
                            const uint32_t wOffN = ak * gw + gN * L.hid + jN * L.nBlk;
                            ch::CopyInNd2Nz<T>(b1, wGM[wOffN], actualK, nNext, gw, L.kChunk);   /* prefetch */
                        }
                        if (firstKb) {
                            if (kIdx == 0 && seg == 0) {
                                ch::MmadBias(c[s], a2, b2, bt[s], mThis, n, actualK);
                            } else {
                                ch::MmadPlain(c[s], a2, b2, mThis, n, actualK);
                            }
                        } else {
                            ch::MmadAccum(c[s], a2, b2, mThis, n, actualK);
                        }
                        sh::PipeWait<AscendC::HardEvent::M_MTE1>();      /* b2 rewritable */
                        if (s + 1 < grpSize) {
                            sh::WaitMte2ToMte1();                        /* prefetch landed */
                            ch::SplitB<T>(b2, b1, actualK, nNext, L.kChunk);
                            sh::WaitMte1ToM();                           /* b2 = B_{s+1} */
                            sh::PipeWait<AscendC::HardEvent::MTE1_MTE2>();   /* b1 free */
                        }
                    }
                }
                a = segEnd;
            }

            /* --- drain the group's segment-`seg` partials to GM --- */
            sh::WaitMToFix();
            for (uint32_t s = 0; s < grpSize; ++s) {
                const uint32_t p = grp + s;
                const uint32_t j = p / fwd::GATES;
                const uint32_t n = (L.nBlk < L.hid - j * L.nBlk) ? L.nBlk : (L.hid - j * L.nBlk);
                const uint32_t nPad = fwd::NPad(n);
                const uint64_t off = fwd::KsPartialOff(mIdx, round, p, seg, roundsPerStrip, S,
                                                       L.hid, L.nBlk, L.mBlk);
                ch::DrainToGM(partGM[off], c[s], mThis, nPad);
            }
            AscendC::PipeBarrier<PIPE_ALL>();
        }
    }
}

}   // namespace proj

#endif   // PROJ_IMPL_H
