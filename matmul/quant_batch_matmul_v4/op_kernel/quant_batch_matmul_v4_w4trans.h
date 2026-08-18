/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd
 * In-kernel ND -> I4ZN weight pre-arrangement for 310P (V200).
 *
 * Replaces the host-side (Python) I4ZN pre-arrangement: x2 arrives as plain ND
 * int4 [K, N] and is converted inside the kernel into the L0B ZN-fractal
 * geometry that QuantBatchMatmulV4MsdV200 expects, staged through a GM
 * workspace region. MMCompute then reads the workspace exactly like it read
 * the host-pre-arranged I4ZN buffer (identical layout contract), so the cube
 * path is untouched.
 *
 * Layouts:
 *   ND   (row-major, little-endian nibbles):
 *     row k, byte j = lo:W[k,2j], hi:W[k,2j+1]        (N/2 bytes per row)
 *   I4ZN (L0B ZN fractal geometry, K0=64 x N0=16, 512B per fractal):
 *     fractal(kf, ng) at byte (kf*NG + ng)*512, KF=K/64, NG=N/16
 *     inner [16 N-rows][32 k-bytes], byte(n16, kb) =
 *       lo:W[64kf+2kb, 16ng+n16], hi:W[64kf+2kb+1, 16ng+n16]
 *
 * 310P constraints honoured (see docs/ND2ZN_int4_fractal_unsupported_archive.md):
 *   - MTE only moves 32B-aligned blocks (blockLen=1 pattern; blockLen>8
 *     truncates to 256B), so the per-nibble gather cannot be a DMA op;
 *   - no vector ShiftLeft/ShiftRight on V200 (nibble extraction goes through
 *     half-domain multiply tricks, see below); no int8 And/Duplicate;
 *   - scalar int32 GetValue/SetValue on UB works (GetValue<int8_t> is broken);
 *   - MTE2 -> scalar/vector visibility requires PipeBarrier<PIPE_MTE2> +
 *     PipeBarrier<PIPE_ALL> (event-flag MTE2_S variant hung: 507014).
 *
 * Per-core private copies (IMPORTANT): each core converts only the ng windows
 * it will itself consume (mirroring the main op's block->core mapping) into
 * its OWN zn region (znOffset + coreIdx*znBytes); the cube path reads its own
 * copy. On-device bisection showed cross-core MTE2 (GM->L1) reads of another
 * core's MTE3-written workspace data return stale bytes — scalar GM reads of
 * the same addresses see correct data. Writer == reader removes the dependency
 * on cross-core MTE visibility; the ownership split additionally cuts the
 * per-core work from a full copy to its consumer share (~coreNum-fold).
 *
 * ── V2 batched pipeline (perf rework, layout contract unchanged) ──
 * The V1 vector engine converted one 32B word column at a time: 8 columns x
 * (1 gather + ~13 elementwise ops + ~19 PipeBarrier) per 2KB window ≈ 141
 * vector ops + ~170 barriers, all serialized. Profiling on T2 (M1K4096N4096)
 * showed W4Trans alone ≈ the whole 4192us kernel (1024 windows/core x ~4.1us).
 * V2 keeps the exact same numerical stream (And(0x0F0F)+Cast for lo, /16 with
 * the -0.46875 floor trick for hi, t-16*floor(t/8) signed fix for lo) but
 * restructures the dataflow:
 *   1. W4T_BATCH (4) consecutive windows of one kf strip per round; their
 *      MTE2 row loads are issued back-to-back (one barrier set) and their 4
 *      I4ZN fractal groups leave in ONE contiguous MTE3 (2KB x 4 = 8KB);
 *   2. the nibble-extraction chain runs ONCE over the whole batch
 *      (8192 elements) instead of 8 x 256 per window: 13 elementwise ops;
 *   3. the k<->n transpose+pack collapses from 64 gathers + 64 casts per
 *      window to ONE 4096-element vgather per window (n-major offset table,
 *      entries in bytes, shared by all windows via per-window src slices of
 *      the [lo|hi] value stream) + ONE 4096-element Cast(half->int4b_t) that
 *      writes the window's 4 fractals in one shot;
 *   4. the gather offset table is built once per core with vector ops
 *      (64 Duplicate rows + one Add outer-sum whose src1 repeat-stride is 0 —
 *      the same mask-reuse pattern as the And below), not 4096 scalar writes.
 * Per window: ~20 vector ops + ~20 barriers + 1 gather (vs ~305 serial units),
 * and per-batch MTE2/MTE3 barrier costs amortize over 4 windows.
 *
 * ── V3 inter-batch ping-pong (this revision) ──
 * In V2 the batches still ran strictly in sequence on the MTE2 side: the
 * PIPE_ALL joins (MTE2->V visibility, frac reuse guard, pre-MTE3) all sit in
 * the MTE2 queue between batch i's loads and batch i+1's loads, so the next
 * batch's GM->UB load could only start AFTER the current batch's whole vector
 * chain retired — MTE2 and the vector engine never overlapped. V3 doubles the
 * staging (winBuf and fracBuf each become 2 rotating slots) and reshapes the
 * per-(curBlock,kf-strip) loop into a software pipeline over a FLATTENED
 * batch sequence (batch = one W4T_BATCH window group; the flattening crosses
 * kf boundaries so the pipeline also works when a block owns <=4 windows):
 *
 *   prologue: load(b0 -> slot0); join;
 *   loop bi:  join(PIPE_ALL); load(bi+1 -> slot[(bi+1)&1]);  // prefetch
 *             convert(bi from slot[bi&1]);                    // vec + MTE3
 *
 * Sync discipline (310P): every cross-engine edge keeps the V2-verified
 * PipeBarrier<PIPE_MTE2>+PipeBarrier<PIPE_ALL> / <PIPE_MTE3>+<PIPE_ALL> /
 * <PIPE_ALL> primitives; the ONLY change is WHERE the joins sit:
 *   - LoadBatch ends with a lone PipeBarrier<PIPE_MTE2> (set point, no ALL
 *     join) so the load stays concurrent with the previous batch's vector
 *     chain;
 *   - the loop-head PIPE_ALL (issued BEFORE the prefetch load) is the single
 *     join that guarantees (a) batch bi-1's vector chain is done before its
 *     win slot — the same physical slot this prefetch overwrites — is
 *     reloaded (WAR), and (b) batch bi's load completed before batch bi's
 *     vector chain reads it (MTE2->V visibility);
 *   - the frac reuse guard is per-slot: the Cast of batch bi only waits for
 *     the MTE3 of batch bi-2 (same slot), so a store never stalls the next
 *     Cast unless it is >1 batch behind.
 * Numerical stream, I4ZN layout contract, per-core ownership split and the
 * V2 batched dataflow itself are untouched; W4T_VECTOR=0 scalar fallback
 * (pure V1 code path) preserved verbatim.
 *
 * ── V4 batch 4 -> 8 windows (this revision) ──
 * V3 left the batch at 4 windows because the V2 code sized every vector
 * scratch buffer per-batch (doubling everything at batch 8 needs ~368KB of
 * UB). But the nibble-extraction chunk loop processes ONE window (2048
 * elements) at a time and already carries a PipeBarrier<PIPE_V> after every
 * single op — chunk c+1 can never observe chunk c's scratch contents. V4
 * therefore rebases xm/g/t1h/t2h/t1i8/hlo to single-chunk (one window) size,
 * reused across the chunks of a batch (a pure WAR on a fully barriered
 * V-pipe chain: no new sync edge, all calcounts stay at 2048), and raises
 * W4T_BATCH to 8. What it buys: for blocks owning 8 windows per kf strip
 * (T2/T3: baseN 512 -> 8 windows) the flattened batch count halves — half
 * the loop-head PIPE_ALL joins, half the per-batch MTE3 issues and frac-slot
 * guards, a 16KB contiguous MTE3 per batch instead of 2x8KB. Blocks owning
 * <= 4 windows (T1 2 / G1 4 / G2 1 after the baseN tiling fix) see no
 * change: cnt < W4T_BATCH takes the identical partial-batch path.
 * win/frac/val/s stay at full per-slot batch size (the ping-pong pipeline
 * and the gather phase need them). Peak UB ≈ 249.6KB with MsdPre leftovers
 * (K=4096), see the budget note at W4T_SLOTS.
 *
 * scalar fallback (W4T_VECTOR=0): pure int32 GetValue/SetValue bit moves
 * (unchanged V1 code path).
 */
#ifndef QUANT_BATCH_MATMUL_V4_W4TRANS_H
#define QUANT_BATCH_MATMUL_V4_W4TRANS_H


#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "quant_batch_matmul_v4_tiling_data.h"

using namespace AscendC;

#ifndef W4T_VECTOR
#define W4T_VECTOR 1
#endif

/* window = 64 k-rows x 32 bytes (64 n values = 4 adjacent n-fractals) */
constexpr uint32_t W4T_WINDOW_ROWS = 64;
constexpr uint32_t W4T_WINDOW_BYTES = 32;
constexpr uint32_t W4T_FRACTAL_BYTES = 512;
constexpr uint32_t W4T_N_IN_FRACTAL = 16;

#if W4T_VECTOR
/* V2: windows converted per MTE2/vector/MTE3 round; V4: 8 windows per batch */
constexpr uint32_t W4T_BATCH = 8;
constexpr uint32_t W4T_WIN_BYTES = W4T_WINDOW_ROWS * W4T_WINDOW_BYTES;      /* 2048 */
constexpr uint32_t W4T_VAL_HALF = 2 * W4T_BATCH * W4T_WIN_BYTES / 2;        /* 16384: lo|hi half streams */
/* V3: ping-pong slot count. UB budget (256KB limit, MsdPre leftovers stay
 * allocated on the same TPipe until after Process).
 * V4 (batch 4 -> 8): the V3 code sized every vector scratch per-batch
 * (xm/g/t1h/t2h/t1i8/hlo at W4T_BATCH granularity) which would need ~368KB at
 * batch 8 — infeasible. But the chunk loop already runs one window (2048
 * elements) at a time with a PipeBarrier<PIPE_V> after EVERY op, so chunk c+1
 * cannot observe chunk c's scratch: the scratch is rebased to single-chunk
 * (one window) size and reused across the chunks (pure WAR on a fully
 * barriered V-pipe chain — no new sync edge, calcounts unchanged at 2048).
 * Budget: win 2x16384 + frac 2x16384 + xm 2048 + g 4096 + t1h 4096 + t2h 4096
 * + t1i8 2048 + hlo 4096 + val 65536 + s 65536 + offT 16384 + mask 256
 * = 233728B (~228.25KB); peak with MsdPre (K=4096: 21248B) ≈ 249.6KB < 256KB. */
constexpr uint32_t W4T_SLOTS = 2;
#endif

class QuantBatchMatmulV4W4TransPre {
public:
    __aicore__ inline QuantBatchMatmulV4W4TransPre() {};

    /* x2: ND int4 [K,N] GM; workSpace: user workspace GM base;
     * znOffset: byte offset of the per-core I4ZN region array inside
     * workSpace (computed by the caller/tiling as parallNum*coreNum*baseM*
     * baseN*sizeof(int16_t); each core adds coreIdx * K*N/2 itself). */
    __aicore__ inline void Init(GM_ADDR x2, GM_ADDR workSpace, uint64_t znOffset,
                                const QuantBatchMatmulV4MsdTilingData *tilingData, TPipe *tPipe);

    __aicore__ inline void Process();

private:
#if W4T_VECTOR
    /* linear batch index -> (kf, w0, cnt) inside one curBlock's flattened
     * (kf x window-group) batch sequence */
    __aicore__ inline void BatchAt(uint32_t idx, uint32_t nbPerKf, uint32_t wStart, uint32_t wEnd,
                                   uint32_t &kf, uint32_t &w0, uint32_t &cnt) const;
    /* MTE2: GM -> UB winBuf_[slot], cnt back-to-back strided loads + lone
     * PIPE_MTE2 set point (the PIPE_ALL join deliberately lives at the loop
     * head so this load overlaps the previous batch's vector chain) */
    __aicore__ inline void LoadBatch(uint32_t kf, uint32_t w0, uint32_t cnt, uint32_t slot);
    /* vector chain + I4ZN pack + MTE3 store: winBuf_[slot] -> fracBuf_[slot] */
    __aicore__ inline void ConvertBatch(uint32_t kf, uint32_t w0, uint32_t cnt, uint32_t slot);
#else
    /* convert one 64k x 32B window (4 fractals, kf/w identify it) */
    __aicore__ inline void ConvertWindow(uint32_t kf, uint32_t w);
#endif

    GlobalTensor<int8_t> x2Global_;   /* ND int4 source (int8 byte view) */
    GlobalTensor<int8_t> znGlobal_;   /* per-core I4ZN region (int8 byte view) */

    TBuf<TPosition::VECCALC> winBuf_;   /* W4T_SLOTS x W4T_BATCH x 2048B source windows (ping-pong) */
    TBuf<TPosition::VECCALC> fracBuf_;  /* W4T_SLOTS x W4T_BATCH x 4 x 512B fractals out (ping-pong) */
#if W4T_VECTOR
    TBuf<TPosition::VECCALC> xmBuf_;    /* And dst (lo-masked bytes) */
    TBuf<TPosition::VECCALC> gBuf_;     /* window bytes as half */
    TBuf<TPosition::VECCALC> t1hBuf_;   /* half staging */
    TBuf<TPosition::VECCALC> t2hBuf_;   /* half staging */
    TBuf<TPosition::VECCALC> t1i8Buf_;  /* int8 staging (floor trick) */
    TBuf<TPosition::VECCALC> hloBuf_;   /* unsigned lo nibble values (half) */
    TBuf<TPosition::VECCALC> valBuf_;   /* [lo 8192 half | hi 8192 half] value streams */
    TBuf<TPosition::VECCALC> sBuf_;     /* vgather dst: n-major k-minor half stream (also
                                          * reused at Init as the TmpP/Q table scratch) */
    TBuf<TPosition::VECCALC> offTBuf_;  /* 4096 uint32 gather offsets (bytes) */
    TBuf<TPosition::VECCALC> maskBuf_;  /* 128 x int16 = 0x0F0F broadcast */
    bool mte3SlotInFlight_[W4T_SLOTS] = {false, false}; /* per-slot fracBuf MTE3 pending */
#else
    /* V1 scalar-fallback resources */
    TBuf<TPosition::VECCALC> offWBuf_;   /* 8 x 64 uint32: gather offsets {8r+wc} */
    TBuf<TPosition::VECCALC> offHBuf_;   /* 4 x 64 uint32: gather offsets {4r+j} */
    TBuf<TPosition::VECCALC> smaskBuf_;  /* 128 x int16 = 0x0F0F broadcast */
#endif

    uint32_t kSize_;
    uint32_t nSize_;
    uint32_t mSize_;
    uint32_t coreIdx_;
    uint32_t coreNum_;
    const TCubeTiling *matmulTiling_;
    TPipe *pipe_;
};

__aicore__ inline void QuantBatchMatmulV4W4TransPre::Init(GM_ADDR x2, GM_ADDR workSpace, uint64_t znOffset,
                                                          const QuantBatchMatmulV4MsdTilingData *tilingData,
                                                          TPipe *tPipe)
{
    x2Global_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(x2));
    kSize_ = tilingData->kSize;
    nSize_ = tilingData->nSize;
    mSize_ = tilingData->mSize;
    coreIdx_ = GetBlockIdx();
    coreNum_ = tilingData->coreNum;
    matmulTiling_ = &(tilingData->matmulTiling);
    uint64_t znBytes = static_cast<uint64_t>(kSize_) * nSize_ / 2;
    znGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(workSpace) + znOffset +
                              static_cast<uint64_t>(coreIdx_) * znBytes);
    pipe_ = tPipe;
#if W4T_VECTOR
    pipe_->InitBuffer(winBuf_, W4T_SLOTS * W4T_BATCH * W4T_WIN_BYTES);
    pipe_->InitBuffer(fracBuf_, W4T_SLOTS * W4T_BATCH * 4 * W4T_FRACTAL_BYTES);
    /* V4: vector scratch at single-window (one chunk) granularity — the chunk
     * loop's per-op PIPE_V barriers already fully order chunk c+1 after chunk
     * c, so per-window reuse is WAR-safe and the batch-8 budget fits (above). */
    pipe_->InitBuffer(xmBuf_, W4T_WIN_BYTES);
    pipe_->InitBuffer(gBuf_, W4T_WIN_BYTES * sizeof(half));
    pipe_->InitBuffer(t1hBuf_, W4T_WIN_BYTES * sizeof(half));
    pipe_->InitBuffer(t2hBuf_, W4T_WIN_BYTES * sizeof(half));
    pipe_->InitBuffer(t1i8Buf_, W4T_WIN_BYTES);
    pipe_->InitBuffer(hloBuf_, W4T_WIN_BYTES * sizeof(half));
    pipe_->InitBuffer(valBuf_, 2 * W4T_VAL_HALF * sizeof(half));
    pipe_->InitBuffer(sBuf_, W4T_BATCH * 2 * W4T_WIN_BYTES * sizeof(half));
    pipe_->InitBuffer(offTBuf_, 4096 * sizeof(uint32_t));
    pipe_->InitBuffer(maskBuf_, 128 * sizeof(int16_t));

    /* lo-nibble mask, built once and reused forever. */
    Duplicate(maskBuf_.Get<int16_t>(), static_cast<int16_t>(0x0F0F), 128);
    PipeBarrier<PIPE_V>();

    /* ── n-major gather offset table (entries in BYTES, m200 vgather rule) ──
     * S[n*64 + k] must fetch, from a per-window value-stream base
     * valLo[w*2048] (val = [lo stream: W4T_VAL_HALF half | hi stream]):
     *   n even (n=2b):  lo[k*32 + b]  -> (k*32 + n/2) * 2        = k*64 + n
     *   n odd  (n=2b+1): hi[k*32 + b] -> (W4T_VAL_HALF + k*32 + (n-1)/2)*2
     *                  = W4T_VAL_HALF*2 + k*64 + n-1
     * i.e. T[n][k] = P[n] + Q[k] with P[n] = (n&1)*W4T_VAL_HALF*2 + (n & ~1),
     * Q[k] = k*64. V4 NOTE: the hi-stream displacement is the val-stream SPLIT
     * POINT (W4T_VAL_HALF * sizeof(half) = 16384B at batch 4, 32768B at
     * batch 8) — it is layout-derived, NOT a free constant. Built with vector
     * ops instead of 4096 scalar SetValues: 64 Duplicate rows (P[n]) + ONE
     * Add outer-sum; Q rides as src1 with src1RepStride = 0 (same fixed-src
     * repeat pattern as the And mask and the yOffset Add in msd_v200
     * ComputeDequant). */
    constexpr uint32_t hiSplitBytes = W4T_VAL_HALF * sizeof(half);
    LocalTensor<int32_t> sScratch = sBuf_.Get<int32_t>();       /* [TmpP 4096 | Q 64] */
    LocalTensor<int32_t> qv = sScratch[4096];
    for (uint32_t k = 0; k < 64; k++) {
        qv.SetValue(k, static_cast<int32_t>(k * 64));
    }
    /* S-pipe SetValue -> V-pipe Add visibility (CreateVecIndex pattern). */
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    for (uint32_t n = 0; n < 64; n++) {
        int32_t pn = static_cast<int32_t>((n & 1U) * hiSplitBytes + (n & ~1U));
        Duplicate(sScratch[n * 64], pn, 64);
    }
    PipeBarrier<PIPE_V>();

    LocalTensor<int32_t> offT = offTBuf_.Get<int32_t>();
    Add(offT, sScratch, qv, (uint64_t)64, 64, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
    PipeBarrier<PIPE_V>();
#else
    pipe_->InitBuffer(winBuf_, W4T_WINDOW_ROWS * W4T_WINDOW_BYTES);
    pipe_->InitBuffer(fracBuf_, 4 * W4T_FRACTAL_BYTES);
    pipe_->InitBuffer(offWBuf_, 8 * 64 * sizeof(uint32_t));
    pipe_->InitBuffer(offHBuf_, 4 * 64 * sizeof(uint32_t));
    pipe_->InitBuffer(smaskBuf_, 128 * sizeof(int16_t));

    /* offset tables + lo-nibble mask, built once and reused forever.
     * int32 tables: X[k] = win32[k*8 + wc]; half tables: col[k] = H[k*4 + j].
     * S-pipe SetValue -> later V-pipe gather: S_V event sync (CreateVecIndex
     * pattern). */
    /* m200 vgather offset-table entries are in BYTES (verified on device:
     * entry 8r fetched src int32[2r]). Convert element indices to bytes. */
    LocalTensor<uint32_t> offW = offWBuf_.Get<uint32_t>();
    for (uint32_t wc = 0; wc < 8; wc++) {
        for (uint32_t r = 0; r < 64; r++) {
            offW.SetValue(wc * 64 + r, (r * 8 + wc) * sizeof(int32_t));
        }
    }
    LocalTensor<uint32_t> offH = offHBuf_.Get<uint32_t>();
    for (uint32_t j = 0; j < 4; j++) {
        for (uint32_t r = 0; r < 64; r++) {
            offH.SetValue(j * 64 + r, (r * 4 + j) * sizeof(half));
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Duplicate(smaskBuf_.Get<int16_t>(), static_cast<int16_t>(0x0F0F), 128);
    PipeBarrier<PIPE_V>();
#endif
}

__aicore__ inline void QuantBatchMatmulV4W4TransPre::Process()
{
    /* Ownership split: mirror the main op's block->core mapping and convert
     * only the ng windows THIS core will consume (writer == reader still
     * holds; work and zn write traffic drop from full-copy to per-consumer
     * share, ~coreNum-fold for the common single-M case). */
    uint32_t kfNum = kSize_ / W4T_WINDOW_ROWS;          /* K % 64 == 0 (tiling) */
    uint32_t baseM = matmulTiling_->baseM;
    uint32_t baseN = matmulTiling_->baseN;
    uint32_t blockDimN = ops::CeilDiv(nSize_, baseN);
    uint32_t blockDimM = ops::CeilDiv(mSize_ * 2, baseM);
    uint32_t curCount = blockDimN * blockDimM;
    for (uint32_t curBlock = coreIdx_; curBlock < curCount; curBlock += coreNum_) {
        uint32_t nIdx = curBlock % blockDimN;           /* mIdx = curBlock / blockDimN, unused here */
        uint32_t curSingleN = baseN;
        if (nIdx == blockDimN - 1) {
            curSingleN = nSize_ - nIdx * baseN;
        }
        uint32_t wStart = nIdx * (baseN / 16) / 4;      /* ngStart/4: first window of this block */
        uint32_t wEnd = wStart + (curSingleN / 16) / 4; /* (ngStart+ngCount)/4 */
#if W4T_VECTOR
        /* ── V3 software pipeline over the flattened (kf x window-group)
         * batch sequence: prefetch(bi+1) || convert(bi). The flattening
         * crosses kf boundaries on purpose — when a block owns <=4 windows
         * (nbPerKf == 1) the only overlap available is between kf strips. ── */
        uint32_t winNum = wEnd - wStart;
        if (winNum == 0) {
            continue;
        }
        uint32_t nbPerKf = (winNum + W4T_BATCH - 1) / W4T_BATCH;
        uint32_t nb = kfNum * nbPerKf;
        uint32_t kfB = 0;
        uint32_t w0B = 0;
        uint32_t cntB = 0;
        BatchAt(0, nbPerKf, wStart, wEnd, kfB, w0B, cntB);
        LoadBatch(kfB, w0B, cntB, 0);
        /* cold-start MTE2 -> V join (LoadBatch ends with the PIPE_MTE2 half
         * of the V2-verified barrier pair). */
        PipeBarrier<PIPE_ALL>();
        for (uint32_t bi = 0; bi < nb; bi++) {
            if (bi + 1 < nb) {
                /* pipeline join, issued BEFORE the prefetch load so the load
                 * itself still runs under batch bi's vector chain. Waiting
                 * here for all previously set barriers buys BOTH:
                 * (a) WAR: batch bi-1's vector chain (reader of slot
                 *     (bi+1)&1, the slot this load overwrites) is retired;
                 * (b) MTE2->V visibility: batch bi's load (set point in
                 *     LoadBatch) is complete before its vector chain below. */
                PipeBarrier<PIPE_ALL>();
                uint32_t kfN = 0;
                uint32_t w0N = 0;
                uint32_t cntN = 0;
                BatchAt(bi + 1, nbPerKf, wStart, wEnd, kfN, w0N, cntN);
                LoadBatch(kfN, w0N, cntN, (bi + 1) & 1U);
            }
            BatchAt(bi, nbPerKf, wStart, wEnd, kfB, w0B, cntB);
            ConvertBatch(kfB, w0B, cntB, bi & 1U);
        }
#else
        for (uint32_t kf = 0; kf < kfNum; kf++) {
            for (uint32_t w = wStart; w < wEnd; w++) {
                ConvertWindow(kf, w);
            }
        }
#endif
    }
#if W4T_VECTOR
    /* drain every in-flight MTE3 before the pipe is torn down / the cube
     * path reuses the workspace (V1 drained per window; V2/V3 defer to here). */
    if (mte3SlotInFlight_[0] || mte3SlotInFlight_[1]) {
        PipeBarrier<PIPE_MTE3>();
        PipeBarrier<PIPE_ALL>();
    }
#endif
}

#if W4T_VECTOR
__aicore__ inline void QuantBatchMatmulV4W4TransPre::BatchAt(uint32_t idx, uint32_t nbPerKf, uint32_t wStart,
                                                             uint32_t wEnd, uint32_t &kf, uint32_t &w0,
                                                             uint32_t &cnt) const
{
    kf = idx / nbPerKf;
    w0 = wStart + (idx - kf * nbPerKf) * W4T_BATCH;
    cnt = wEnd - w0;
    if (cnt > W4T_BATCH) {
        cnt = W4T_BATCH;
    }
}

__aicore__ inline void QuantBatchMatmulV4W4TransPre::LoadBatch(uint32_t kf, uint32_t w0, uint32_t cnt, uint32_t slot)
{
    LocalTensor<int8_t> win = winBuf_.Get<int8_t>();
    uint32_t slotOff = slot * W4T_BATCH * W4T_WIN_BYTES;   /* int8 elements, 32B aligned */
    uint32_t rowBytes = nSize_ / 2;                        /* ND row size in bytes */

    /* ── MTE2: GM -> UB, one 64x32B strided load per window, issued
     * back-to-back so the MTE2 engine keeps the bursts pipelined (blockLen=1,
     * 310P safe; same scheme as the msd_v200 K_C per-fractal x1 loads). ── */
    uint16_t srcStride = static_cast<uint16_t>(rowBytes / 32U - 1U);
    for (uint32_t w = 0; w < cnt; w++) {
        uint64_t gmOff = static_cast<uint64_t>(kf) * W4T_WINDOW_ROWS * rowBytes +
                         static_cast<uint64_t>(w0 + w) * W4T_WINDOW_BYTES;
        DataCopy(win[slotOff + w * W4T_WIN_BYTES], x2Global_[gmOff],
                 DataCopyParams{static_cast<uint16_t>(W4T_WINDOW_ROWS), 1, srcStride, 0});
    }
    /* set point only (the copy-complete event later waited by the loop-head
     * PIPE_ALL). Deliberately NO PIPE_ALL here: a full join after the load
     * would re-serialize this load against the previous batch's vector chain,
     * which is exactly the V2 behaviour V3 removes. */
    PipeBarrier<PIPE_MTE2>();
}

__aicore__ inline void QuantBatchMatmulV4W4TransPre::ConvertBatch(uint32_t kf, uint32_t w0, uint32_t cnt, uint32_t slot)
{
    LocalTensor<int8_t> win = winBuf_.Get<int8_t>();
    const uint32_t winSlot = slot * W4T_BATCH * W4T_WIN_BYTES;          /* int8 elements */
    const uint32_t fracSlot = slot * W4T_BATCH * 4 * W4T_FRACTAL_BYTES; /* int8 elements */

    /* ── nibble extraction over the whole batch (cnt x 2048 elements) ──
     * Same numerical stream as V1, elementwise, so indexing is preserved:
     * stream element e = w*2048 + k*32 + b  (row k, byte b of window w).
     * Processed in 4096-element chunks so every calcount stays at/below the
     * sizes already exercised by the baseline MSD vector path (Cast ~4112,
     * Muls 4096, Add 8192). */
    LocalTensor<int16_t> win16 = win.ReinterpretCast<int16_t>();
    LocalTensor<int16_t> xm16 = xmBuf_.Get<int16_t>();
    LocalTensor<int8_t> xm8 = xmBuf_.Get<int8_t>();
    LocalTensor<half> g = gBuf_.Get<half>();
    LocalTensor<half> t1h = t1hBuf_.Get<half>();
    LocalTensor<half> t2h = t2hBuf_.Get<half>();
    LocalTensor<int8_t> t1i8 = t1i8Buf_.Get<int8_t>();
    LocalTensor<half> hlo = hloBuf_.Get<half>();
    /* value streams: valLo (signed lo values) then valHi (hi values), each
     * W4T_VAL_HALF half (one window = 2048 half slice); per-window gather
     * slices start at val[w*2048], hi picked via the split-point offsets. */
    LocalTensor<half> valLo = valBuf_.Get<half>();
    LocalTensor<half> valHi = valBuf_.GetWithOffset<half>(W4T_VAL_HALF, W4T_VAL_HALF * sizeof(half));

    constexpr uint32_t ce = 2048;                    /* chunk = one window: elements (bytes/halfs) */
    for (uint32_t c = 0; c < cnt; c++) {
        /* V4: scratch (xm/g/t1h/t2h/t1i8/hlo) is single-chunk and rebased to
         * offset 0 — chunk c+1 reuses it only after chunk c's last op retired
         * (every op above carries its own PipeBarrier<PIPE_V>). The win slot
         * read base and the val-stream write base stay per-chunk. */
        uint32_t vb = c * ce;                        /* value-stream element base (val, whole batch) */
        uint32_t w8 = winSlot + c * ce;              /* int8 element base inside the win slot */
        uint32_t w16 = w8 / 2U;                      /* int16 element base inside the win slot */

        /* 1) lo nibble values: And(0x0F0F) keeps each byte's low nibble in
         * place, then int8 view -> half gives per-byte values 0..15. One
         * 256B call per repeat (V1-exact single-repeat form; the calls are
         * independent — disjoint 256B dsts — so no interleaved barriers). */
        for (uint32_t r = 0; r < ce / 256; r++) {
            And(xm16[r * 128], win16[w16 + r * 128], maskBuf_.Get<int16_t>(), 128, 1,
                {1, 1, 1, 8, 8, 0});
        }
        PipeBarrier<PIPE_V>();
        Cast(hlo, xm8, RoundMode::CAST_NONE, ce);
        PipeBarrier<PIPE_V>();

        /* 2) hi nibble values: byte -> half (exact for -128..127), /16 with
         * the -0.46875 offset makes round-to-nearest behave as floor
         * (x1-preprocess verified trick); result is the arithmetic-shifted
         * nibble in [-8,7]. */
        Cast(g, win[w8], RoundMode::CAST_NONE, ce);
        PipeBarrier<PIPE_V>();
        Muls(t1h, g, static_cast<half>(0.0625), ce);
        PipeBarrier<PIPE_V>();
        Adds(t2h, t1h, static_cast<half>(-0.46875), ce);
        PipeBarrier<PIPE_V>();
        Cast(t1i8, t2h, RoundMode::CAST_NONE, ce);
        PipeBarrier<PIPE_V>();
        Cast(valHi[vb], t1i8, RoundMode::CAST_NONE, ce);
        PipeBarrier<PIPE_V>();

        /* 3) signed fix for lo: t in [0,15] exceeds int4b_t range; map to
         * t - 16*floor(t/8) which shares the low nibble bits. floor(t/8) via
         * the same -0.4375 (= -3.5/8) offset trick. */
        Muls(t1h, hlo, static_cast<half>(0.125), ce);
        PipeBarrier<PIPE_V>();
        Adds(t2h, t1h, static_cast<half>(-0.4375), ce);
        PipeBarrier<PIPE_V>();
        Cast(t1i8, t2h, RoundMode::CAST_NONE, ce);
        PipeBarrier<PIPE_V>();
        Cast(t1h, t1i8, RoundMode::CAST_NONE, ce);
        PipeBarrier<PIPE_V>();
        Muls(t2h, t1h, static_cast<half>(-16.0), ce);
        PipeBarrier<PIPE_V>();
        Add(valLo[vb], hlo, t2h, ce);
        PipeBarrier<PIPE_V>();
    }

    /* 4) transpose + pack: per window 32 x 128-element vgathers (each one
     * single vgather instruction — the V1-proven form; a 4096-count call
     * wraps the same instructions but the explicit split keeps every call on
     * the device-verified path) build the n-major k-minor half stream S[n][k]
     * (lo/hi picked by the offset table), then Cast(half->int4b_t)
     * auto-packs consecutive k pairs (lo = even k) straight into the window's
     * 4 contiguous I4ZN fractals. All gather calls are mutually independent
     * (disjoint dst slices, shared src slices/read-only table) so they are
     * issued without interleaved barriers; one barrier guards the consumers. */
    LocalTensor<half> s = sBuf_.Get<half>();
    LocalTensor<uint32_t> offT = offTBuf_.Get<uint32_t>();
    for (uint32_t w = 0; w < cnt; w++) {
        for (uint32_t t = 0; t < 4096 / 128; t++) {
            Gather(s[w * 4096 + t * 128], valLo[w * 2048], offT[t * 128], 0, 128);
        }
    }
    PipeBarrier<PIPE_V>();

    /* fracBuf slot reuse guard: the previous MTE3 reading THIS slot (batch
     * bi-2) must have finished before this batch's Cast overwrites it. The
     * barrier waits for all prior MTE3 sets (V2-verified PIPE_MTE3 +
     * PIPE_ALL pattern), so both slot flags can be cleared. */
    if (mte3SlotInFlight_[slot]) {
        PipeBarrier<PIPE_MTE3>();
        PipeBarrier<PIPE_ALL>();
        mte3SlotInFlight_[0] = false;
        mte3SlotInFlight_[1] = false;
    }
    LocalTensor<int8_t> frac = fracBuf_.Get<int8_t>();
    LocalTensor<int4b_t> fracI4 = frac.ReinterpretCast<int4b_t>();
    const uint32_t fracSlotI4 = fracSlot * 2;   /* int4b_t elements: 2 per byte */
    for (uint32_t w = 0; w < cnt; w++) {
        /* window slot = 2048B = 4096 int4b_t elements (4-bit granularity,
         * same indexing rule as V1's fracI4[(n/16)*1024 ...]) */
        Cast(fracI4[fracSlotI4 + w * 4096], s[w * 4096], RoundMode::CAST_NONE, 4096);
    }
    PipeBarrier<PIPE_ALL>();

    /* ── MTE3: UB -> GM, ONE contiguous copy for all cnt windows' fractals
     * (fractal groups of consecutive windows are contiguous in zn). ── */
    uint32_t ngNum = nSize_ / W4T_N_IN_FRACTAL;              /* NG */
    uint64_t znBase = (static_cast<uint64_t>(kf) * ngNum + static_cast<uint64_t>(w0) * 4U) *
                      W4T_FRACTAL_BYTES;
    DataCopy(znGlobal_[znBase], frac[fracSlot],
             DataCopyParams{static_cast<uint16_t>(cnt * 4U * W4T_FRACTAL_BYTES / 32U), 1, 0, 0});
    mte3SlotInFlight_[slot] = true;
}
#else
__aicore__ inline void QuantBatchMatmulV4W4TransPre::ConvertWindow(uint32_t kf, uint32_t w)
{
    LocalTensor<int8_t> win = winBuf_.Get<int8_t>();
    LocalTensor<int8_t> frac = fracBuf_.Get<int8_t>();
    LocalTensor<int32_t> win32 = win.ReinterpretCast<int32_t>();

    /* ── MTE2: GM -> UB, 64 rows x 32B blocks (blockLen=1, 310P safe) ── */
    uint32_t rowBytes = nSize_ / 2;                        /* ND row size in bytes */
    uint16_t srcStride = static_cast<uint16_t>(rowBytes / 32U - 1U);
    uint64_t gmOff = static_cast<uint64_t>(kf) * W4T_WINDOW_ROWS * rowBytes +
                     static_cast<uint64_t>(w) * W4T_WINDOW_BYTES;
    DataCopy(win, x2Global_[gmOff], DataCopyParams{static_cast<uint16_t>(W4T_WINDOW_ROWS), 1, srcStride, 0});
    /* MTE2 -> scalar/vector visibility: verified 310P pattern (arch20 scalar
     * kernel): PipeBarrier<PIPE_MTE2> + PipeBarrier<PIPE_ALL>. */
    PipeBarrier<PIPE_MTE2>();
    PipeBarrier<PIPE_ALL>();

    /* ── scalar nibble transpose (pure bit moves, no signed math) ──
     * win as int32: row r word c at win32[r*8 + c] (32B = 8 int32 per row).
     * For fractal f (=ng 4w+f), target row n16 (=n 4w*16+f*16+n16):
     *   source byte col = (f*16 + n16) / 2, nibble sel = (f*16 + n16) % 2.
     * Out word j of the row packs k = 8j..8j+7 as nibbles (lo = even k). */
    LocalTensor<int32_t> frac32 = frac.ReinterpretCast<int32_t>();
    for (uint32_t f = 0; f < 4; f++) {
        for (uint32_t n16 = 0; n16 < W4T_N_IN_FRACTAL; n16++) {
            uint32_t byteCol = (f * W4T_N_IN_FRACTAL + n16) >> 1;    /* within 32B row */
            uint32_t nibShift = ((f * W4T_N_IN_FRACTAL + n16) & 1U) * 4U;
            uint32_t wordCol = byteCol >> 2;                          /* int32 col in row */
            uint32_t byteInWord = (byteCol & 3U) * 8U;                /* bit offset of byte */
            uint32_t outBase = f * 128U + n16 * 8U;                   /* 128 int32 per fractal */
            for (uint32_t j = 0; j < 8; j++) {
                uint32_t word = 0;
                for (uint32_t kk = 0; kk < 8; kk++) {
                    uint32_t row = j * 8U + kk;                       /* k within window */
                    uint32_t byteVal = (static_cast<uint32_t>(
                        win32.GetValue(row * 8U + wordCol)) >> byteInWord) & 0xFFU;
                    word |= ((byteVal >> nibShift) & 0xFU) << (4U * kk);
                }
                frac32.SetValue(outBase + j, static_cast<int32_t>(word));
            }
        }
    }

    /* ── MTE3: UB -> GM, one 512B fractal per copy (16 x 32B blocks) ──
     * vector/scalar writes -> MTE3 visibility via PIPE_ALL. */
    PipeBarrier<PIPE_ALL>();
    uint32_t ngNum = nSize_ / W4T_N_IN_FRACTAL;              /* NG */
    uint64_t znBase = (static_cast<uint64_t>(kf) * ngNum + static_cast<uint64_t>(w) * 4U) *
                      W4T_FRACTAL_BYTES;
    for (uint32_t f = 0; f < 4; f++) {
        DataCopy(znGlobal_[znBase + f * W4T_FRACTAL_BYTES], frac[f * W4T_FRACTAL_BYTES],
                 DataCopyParams{W4T_FRACTAL_BYTES / 32U, 1, 0, 0});
    }
    /* fractal buffer reuse guard: next window's writes must wait for these
     * MTE3 reads (verified PIPE_MTE3 + PIPE_ALL pattern). */
    PipeBarrier<PIPE_MTE3>();
    PipeBarrier<PIPE_ALL>();
}
#endif

#endif // QUANT_BATCH_MATMUL_V4_W4TRANS_H
