/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd
 * In-kernel FRACTAL_NZ -> I4ZN weight conversion for 310P (V200).
 *
 * Replaces the host-side (Python) I4ZN pre-arrangement: x2 arrives as CANN
 * FRACTAL_NZ int4 (host-packed, compare_w4a8_msd.py nd_to_nzpack) and is
 * converted inside the kernel into the L0B ZN-fractal geometry that
 * QuantBatchMatmulV4MsdV200 expects, staged through a GM workspace region.
 * MMCompute then reads the workspace exactly like it read the host-pre-arranged
 * I4ZN buffer (identical layout contract), so the cube path is untouched.
 *
 * Layouts:
 *   NZ   (CANN FRACTAL_NZ; int4 L1 fractal = 16 x (32B/0.5B) = 16k x 64n,
 *     512B per fractal, column-major grid — see 数据排布格式 doc):
 *     (K, N) -> (N1, K1, K0=16, N0=64), K1=K/16, N1=N/64;
 *     fractal(nm, km) at byte ((nm * K1) + km) * 512, inner [16 k-rows]
 *     [32 n-bytes]; byte(kr, j) = lo:W[16km+kr, 64nm+2j], hi:W[16km+kr,
 *     64nm+2j+1]   (little-endian N-adjacent nibbles, same pairing as ND)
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
 * ── V5 companion-mask nibble extraction + single-call gather (this revision) ──
 * Per-window profiling (T2): W4Trans issues ~21 extraction calls + 13
 * PipeBarrier<PIPE_V> + 32 Gather call sites + 1 Cast per 2048B window; at the
 * measured ~4.4ns/unit scalar issue wall that is the bulk of the 848us Vector /
 * 310us Scalar budget. V5 keeps the val-stream layout, the gather offset table,
 * the I4ZN contract and the V3/V4 pipeline untouched, and only rewrites WHAT
 * the vector chain is made of:
 *   1. nibble extraction becomes pure-bit companion-mask arithmetic:
 *      t = b&0x0F, t8 = b&0x08 (companion And), h4 = (int8)(b&0xF0) = h<<4
 *      (sign survives the int8 reinterpretation). Then
 *        valLo = t - 2*t8            (== t - 16*floor(t/8), the V1..V4 value)
 *        valHi = h4 * 0.0625         (== floor((16h+l)/16),  the V1..V4 value)
 *      Both identities are exact integer arithmetic — the V1/V4 stream relied
 *      on round-to-nearest floor TRICKS (-0.46875/-0.4375 offsets), V5 needs
 *      no rounding at all, so the nibble stream is bit-identical by algebra,
 *      not by verified accident.
 *      Chain per window: 3 And + 3 Cast + 2 Muls + 1 Add = 9 calls with 5
 *      barriers (was 8 And calls + 13 ops + 13 barriers). The two lo-related
 *      Ands are independent (disjoint dsts) as are their Casts; the hi And
 *      reuses And-dst #0 one barrier after its Cast retired (WAR).
 *   2. the per-window gather loop collapses from 32 x 128-element calls to
 *      ONE 4096-element calcount call (repeatTime=32 <= 255): the Level-2
 *      wrapper issues the same vgather micro-instructions with the offset
 *      table advancing 128 entries per repeat — 31 fewer scalar call sites
 *      per window (in-repo precedent: fused_linear_online_max_sum issues
 *      calcount-based Gathers far above one repeat).
 * UB budget shrinks (xm/g/t1h/t2h/t1i8 staging dropped for x0/x1/chh):
 * ~226.0KB + MsdPre leftovers, see the note at W4T_SLOTS.
 *
 * ── V6 whole-batch extraction chunk + scratch overlay on sBuf (this revision)──
 * V5 still walked the extraction chain ONE WINDOW (2048 elements) at a time:
 * 8 chunks x (9 calls + 6 PIPE_V barriers) = 72 calls + 48 barriers per full
 * batch, all scalar-issued at the ~4.4ns/unit wall. But nothing in the chain
 * is window-quantized — every op is a flat calcount over a contiguous slice,
 * so the chunk size is a pure issue-count knob. V6 raises it to the WHOLE
 * batch (cnt x 2048 <= 16384 elements) in ONE pass: 9 calls + 6 barriers per
 * batch (8x fewer issue units; a partial batch just runs a proportionally
 * smaller calcount — still one pass). Three enablers, none of
 * which touches the numerical stream (still the exact V5 identities):
 *   1. hlo staging dropped: Cast(t) lands DIRECTLY in the valLo stream slice
 *      and the final Add runs IN PLACE (Add(valLo, valLo, chh)) — elementwise
 *      dst==src1 aliasing, the same execution model the V5 code already
 *      relies on for its in-place Muls; operands are bit-identical to V5's
 *      Add(valLo, hlo, chh) because valLo held exactly hlo after the Cast.
 *      Scratch shrinks from 6 to 4 chunk-units.
 *   2. scratch (x0 / x1 / chh = 16KB + 16KB + 32KB = 64KB) OVERLAYS sBuf:
 *      during the extraction phase sBuf is dead by construction (its only
 *      users are the Init-time offset-table build and the gather phase, both
 *      fully ordered around the extraction by PIPE_V barriers), so the four
 *      standalone V5 scratch TBufs disappear and the batch-8 whole-chunk
 *      budget fits with room to spare (see W4T_SLOTS).
 *   3. partial batches (cnt < 8) simply run a proportionally smaller calcount
 *      (ce = cnt * 2048); the scratch offsets stay at their full-batch layout.
 * Barrier audit of the remaining 6 PIPE_V: {A0,A1} pair, {C0,C1} pair and
 * {M0,M1} pair keep V5's disjoint-dst back-to-back issue; every surviving
 * barrier is a genuine edge (RAW And->Cast, WAR x0 reuse, RAW Cast->Muls,
 * RAW Muls->Add, Add->gather RAW-on-val + WAR-on-scratch). The one removable
 * edge (the x0 WAR) would need a third int8 scratch unit (80KB > 64KB sBuf)
 * — not affordable at whole-batch chunk; documented trade-off.
 * Gather phase (one 4096-calcount call per window), Cast->I4ZN pack, MTE2/
 * MTE3 structure and the V3 ping-pong pipeline are untouched.
 *
 * ── V7 vgather -> v4dtrans + strided UB copy (this revision) ──
 * Profiling (n3, T2): W4Trans Vector 567us of the 719us kernel, ~560us of it
 * the vgather micro-instruction issue wall: 32 micro vgathers per window x
 * 4096 windows x ~4.3ns. The gather's only job is the (k,b) -> (b,k)
 * transpose of the two value streams plus the lo/hi row interleave:
 *   S[2b][k]   = valLo[w*2048 + k*32 + b]
 *   S[2b+1][k] = valHi[w*2048 + k*32 + b]
 * A 2D strided DataCopy alone cannot express it (a transpose needs
 * block-INTERIOR interleaving on one side; verified against the m200
 * copy_ubuf_to_ubuf descriptor semantics — blocks are (src-contiguous,
 * dst-contiguous) pairs). But 310P3 DOES have hardware transpose:
 * Intrinsic_v4dtrans (NCHW<->NHWC), exposed as
 * Transpose(dst, src, tmp, TransposeParamsExt) — per n it transposes a
 * [C, HW] row-major tile into [HW, C] (dst[hw*C+c] = src[c*HW+hw]; geometry
 * cross-checked against the layer_norm_grad_v3 DoTranspose reference and the
 * dav_m200 Brcb 8x8 v4dtrans call). Viewing a window's valLo slice as
 * [C=64 k-rows, HW=32 b-cols], one v4dtrans emits E = valLo^T with
 * E[b*64+k] = valLo[k*32+b] — exactly the 32 even S rows; valHi likewise
 * gives the 32 odd rows. The final row interleave (128B rows, 256B period)
 * IS a 2D strided copy: DataCopyParams{32, 4, 0, 4} x2 per window.
 * Per window: 2 v4dtrans + 2 strided UB->UB copies (4 issue units) replace
 * the 32-micro vgather call; the Cast(half->int4b_t) pack, the I4ZN byte
 * contract, the V6 whole-batch extraction, the win/frac ping-pong and the
 * MTE2/MTE3 structure are untouched (numerically the transpose+copies are
 * pure bit moves, so S is bit-identical to the gather's S by construction).
 * E/H staging (2 x 4KB ping-pong pairs) OVERLAYS the dead winBuf slot: the
 * slot's only readers are the extraction chain (finished, PIPE_V-joined)
 * and the next-but-one batch's LoadBatch (2 iterations away behind the
 * loop-head PIPE_ALL) — no new cross-engine edge, every surviving edge is
 * the V-verified PipeBarrier<PIPE_V> pattern. The 4096-entry gather offset
 * table (offT) and its Init-time build are deleted with it (its only
 * consumer was the gather).
 *
 * ── V8 chunk-merged transpose: [k][w][b] loads + 2-window v4dtrans pairs ──
 * Profiling (V7.1, T2): W4Trans Vector 162.7us of the 282us task — the V7
 * transpose phase still issues 4 units per window (2 v4dtrans + 2 strided
 * copies; 16T+16C+8bar per 8-window batch), and LoadBatch still issues cnt
 * blockLen=1 descriptors whose 32B blocks stride rowBytes apart — a
 * 32B-granular gather pattern on the MTE2/DRAM side. V8 merges BOTH sides
 * at the source, at chunk width 2:
 *   1) LoadBatch re-strips to [k][w][b] k-major order: ONE descriptor per
 *      <=2-window chunk (blockLen = pw*32B <= 64B, under the 310P
 *      "blockLen>8 truncates to 256B" wall) fetches pw consecutive windows'
 *      32B row spans CONTIGUOUSLY (adjacent inside the ND row), so the win
 *      slot lands as ceil(cnt/2) dense [C=64, HW=pw*32] tiles and MTE2
 *      descriptors drop cnt -> ceil(cnt/2) per batch (8 -> 4 on T2).
 *   2) the extraction pass is order-agnostic (flat And/Cast/Muls/Add), so
 *      valLo/valHi inherit the [C=64, HW=pw*32] tile geometry for free —
 *      the Cast product IS the v4dtrans src tile, no re-layout move at all;
 *      ONE Transpose per chunk (per stream) covers pw windows, emitting
 *      E = [E_w0 | E_w1] contiguous (64-half rows each).
 *   3) the S row interleave merges the same way: even S rows of pw
 *      consecutive windows sit at a uniform 256B period (128B row + 128B
 *      gap — the window boundary INCLUDED: consecutive S windows are 8192B
 *      apart, last even row of w ends 128B before w+1's first), so ONE
 *      {pw*32, 4, 0, 4} copy per chunk per side replaces pw copies.
 * Per 8-window batch: 8 v4dtrans + 8 copies + 8 barriers (was 16+16+8) with
 * V7's back-to-back T(E)/T(H) issue pattern and same-slot [E|H] staging
 * PRESERVED — board measurement (two earlier V8 drafts) showed the segment
 * is v4dtrans-EXECUTION-bound, so issue-count cuts only pay while the two
 * transposes of a chunk still overlap: a 4-window-chunk draft (HW=128,
 * serialized E/H staging) ran T2 +7.8%, and a frac-slot H draft whose MTE3
 * guard PIPE_ALL re-serialized the transposes against the next batch's MTE2
 * prefetch ran the cnt=1 shape +4%. The per-window Cast(half->int4b_t) pack
 * also merges into flat calls capped at the V6-proven 16384 calcount (S and
 * fracI4 are both contiguous across the batch). Bit-exactness: load/
 * transpose/copy/Cast are pure bit moves over the SAME value stream
 * (extraction arithmetic unchanged, only placement); S per-window layout
 * s[w*4096] and the I4ZN byte contract are untouched. v4dtrans geometry for
 * HW=64 is BOARD-VERIFIED bit-exact by this revision's precision runs
 * (HW=32 was the V7 verification).
 *
 * ── V9 ND input -> CANN FRACTAL_NZ input (this revision) ──
 * The x2 input contract changes from ND (row-major [K, N]) to standard
 * FRACTAL_NZ (layout above; packed on the host by nd_to_nzpack). Key property:
 * conversion window (kf, w) = NZ fractals (nm=w, km=4kf..4kf+3) — ONE fully
 * linear 2KB GM span at ((w * K1) + 4kf) * 512 whose byte content is IDENTICAL
 * to the ND window's 2KB ([64 k][32B N-adjacent pairs]; an NZ fractal row
 * holds the same N-adjacent nibbles an ND row-span holds — CPU-verified for
 * every (kf, w) across the eval shapes before this change landed). Therefore
 * ConvertBatch is UNTOUCHED: extraction, transposes, Cast pack, MTE3 and the
 * V3 ping-pong all run bit-identical over the same window bytes; only the GM
 * addressing in LoadBatch (and the scalar fallback) changes. Per window ONE
 * descriptor {blockCount=64, blockLen=1, srcStride=0, dstStride=pw-1} reads
 * the linear 2KB (srcStride=0 consecutive 32B blocks = the proven linear-read
 * idiom, cf. the msd_v200 zn loads) and lands it at the same V8 [chunk][k]
 * [pw*32B] slot tiles — the stride moved from the DRAM-facing src (V8 ND:
 * 64B bursts strided rowBytes apart, a 32B-granular gather pattern on the
 * MTE2/DRAM side, r4p1 impl note direction (d)) to the UB-facing dst. NZ
 * makes every window load a linear 2KB read. Descriptors are cnt per batch
 * (was ceil(cnt/2)), each moving a linear 2KB. Constraints unchanged
 * (K%64 && N%64 already imply NZ's K%16 && N%64).
 *
 * scalar fallback (W4T_VECTOR=0): pure int32 GetValue/SetValue bit moves
 * (unchanged V1 code path; V9 NZ addressing only).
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
constexpr uint32_t W4T_K_IN_NZ_FRACTAL = 16;  /* NZ input fractal: 16 k-rows x 64 n (32B) */

#if W4T_VECTOR
/* V2: windows converted per MTE2/vector/MTE3 round; V4: 8 windows per batch */
constexpr uint32_t W4T_BATCH = 8;
constexpr uint32_t W4T_WIN_BYTES = W4T_WINDOW_ROWS * W4T_WINDOW_BYTES;      /* 2048 */
constexpr uint32_t W4T_VAL_HALF = 2 * W4T_BATCH * W4T_WIN_BYTES / 2;        /* 16384: lo|hi half streams */
/* V6: the extraction chunk is the WHOLE batch (cnt x 2048 <= 16384 elements)
 * — one 9-call/6-barrier pass per batch instead of 8 window-sized passes. */
constexpr uint32_t W4T_CHUNK_BYTES = W4T_BATCH * W4T_WIN_BYTES;             /* 16384 */
/* V3: ping-pong slot count. UB budget (256KB limit, MsdPre leftovers stay
 * allocated on the same TPipe until after Process).
 * V4 (batch 4 -> 8): the V3 code sized every vector scratch per-batch
 * (xm/g/t1h/t2h/t1i8/hlo at W4T_BATCH granularity) which would need ~368KB at
 * batch 8 — infeasible. But the chunk loop already runs one window (2048
 * elements) at a time with a PipeBarrier<PIPE_V> after EVERY op, so chunk c+1
 * cannot observe chunk c's scratch: the scratch is rebased to single-chunk
 * (one window) size and reused across the chunks (pure WAR on a fully
 * barriered V-pipe chain — no new sync edge, calcounts unchanged at 2048).
 * V5 budget: 226048B (win 2x16384 + frac 2x16384 + x0/x1 2x2048 + hlo/chh
 * 2x4096 + val 65536 + s 65536 + offT 16384 + masks 3x256).
 * V6 budget: whole-batch scratch would need 6 x 16384 = 98384B standalone —
 * infeasible. Dropping the hlo stager (in-place Add, 4 chunk-units = 65536B)
 * still would not fit in the 256KB-21248B envelope next to the 212992B of
 * fixed buffers. Instead the scratch OVERLAYS sBuf, which is provably dead
 * during the extraction phase (sBuf's only users are the Init-time offT
 * build and the gather/Cast phase, both separated from the extraction by
 * PIPE_V barriers; batch bi+1's extraction is ordered after batch bi's
 * gather-Cast by the loop-head PIPE_ALL). Remaining allocations:
 * win 2x16384 + frac 2x16384 + val 65536 + s 65536 (incl. the 64KB scratch
 * overlay: x0 @0, x1 @16384, chh @32768) + offT 16384 + masks 3x256
 * = 213760B (~208.75KB); peak with MsdPre (K=4096: 21248B) = 235008B
 * < 262144B with ~27KB slack. */
constexpr uint32_t W4T_SLOTS = 2;
#endif

class QuantBatchMatmulV4W4TransPre {
public:
    __aicore__ inline QuantBatchMatmulV4W4TransPre() {};

    /* x2: FRACTAL_NZ int4 GM (logical [K,N], same byte count as the old ND
     * pack — see the header layout note); workSpace: user workspace GM base;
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

    TBuf<TPosition::VECCALC> winBuf_;   /* W4T_SLOTS x W4T_BATCH x 2048B source windows (ping-pong);
                                          * V7: also the transpose-phase E/H staging (dead slot reuse) */
    TBuf<TPosition::VECCALC> fracBuf_;  /* W4T_SLOTS x W4T_BATCH x 4 x 512B fractals out (ping-pong) */
#if W4T_VECTOR
    /* V6: the V5 standalone extraction scratch TBufs (x0/x1/hlo/chh) are GONE
     * — the whole-batch scratch (x0 / x1 / chh, 4 chunk-units = 64KB) overlays
     * sBuf, which is dead during the extraction phase (header V6 note). */
    TBuf<TPosition::VECCALC> valBuf_;   /* [lo 8192 half | hi 8192 half] value streams */
    TBuf<TPosition::VECCALC> sBuf_;     /* S dst: n-major k-minor half stream (also,
                                          * V6, the extraction-phase scratch arena:
                                          * x0 @0, x1 @16384, chh @32768; V7 drops the
                                          * Init-time offT scratch use — offT is gone) */
    TBuf<TPosition::VECCALC> maskBuf_;  /* 128 x int16 = 0x0F0F broadcast */
    TBuf<TPosition::VECCALC> mask08Buf_;/* 128 x int16 = 0x0808 broadcast */
    TBuf<TPosition::VECCALC> maskF0Buf_;/* 128 x int16 = 0xF0F0 broadcast */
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
     * c, so per-window reuse is WAR-safe and the batch-8 budget fits (above).
     * V5: the floor-trick staging buffers are replaced by the two And dsts and
     * the companion half stager (budget note at W4T_SLOTS).
     * V6: no standalone scratch allocations at all — the whole-batch scratch
     * (x0/x1/chh) overlays sBuf inside ConvertBatch (sBuf is dead during the
     * extraction phase; header V6 note). */
    pipe_->InitBuffer(valBuf_, 2 * W4T_VAL_HALF * sizeof(half));
    pipe_->InitBuffer(sBuf_, W4T_BATCH * 2 * W4T_WIN_BYTES * sizeof(half));
    pipe_->InitBuffer(maskBuf_, 128 * sizeof(int16_t));
    pipe_->InitBuffer(mask08Buf_, 128 * sizeof(int16_t));
    pipe_->InitBuffer(maskF0Buf_, 128 * sizeof(int16_t));

    /* nibble masks (lo value / lo sign companion / hi nibble in place), built
     * once and reused forever. V7: the 4096-entry gather offset table and its
     * Init-time build (sScratch/qv outer-sum on sBuf) are GONE — the gather
     * phase is now a hardware v4dtrans + strided copies and needs no table. */
    Duplicate(maskBuf_.Get<int16_t>(), static_cast<int16_t>(0x0F0F), 128);
    Duplicate(mask08Buf_.Get<int16_t>(), static_cast<int16_t>(0x0808), 128);
    Duplicate(maskF0Buf_.Get<int16_t>(), static_cast<int16_t>(0xF0F0), 128);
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

    /* ── MTE2: GM -> UB in [k][w][b] k-major order from FRACTAL_NZ input
     * (V9): window (kf, w) = fractals (nm=w, km=4kf..4kf+3) = ONE linear 2KB
     * GM span at ((w * K1) + 4kf) * 512 (K1 = K/16), byte-identical to the ND
     * window V8 fetched with 64B bursts strided rowBytes apart — only the GM
     * placement differs, so the whole downstream chain is untouched. One
     * descriptor per window: 64 source-contiguous 32B blocks (srcStride=0,
     * the proven linear-read idiom) scattered into the V8 slot geometry by
     * dstStride = pw-1 (row pitch pw*32B; window lw at byte offset lw*32) —
     * the stride moved from the DRAM-facing src to the UB-facing dst.
     * Descriptors are cnt per batch (was ceil(cnt/2)), each a linear 2KB. ── */
    const uint32_t kFractalNum = kSize_ / W4T_K_IN_NZ_FRACTAL;       /* K1 = K/16 */
    const uint32_t kmPerKf = W4T_WINDOW_ROWS / W4T_K_IN_NZ_FRACTAL;  /* 4 NZ fractals per window */
    uint32_t off = slotOff;                                          /* int8 elements */
    for (uint32_t c = 0; c * 2U < cnt; c++) {
        uint32_t pw = cnt - c * 2U;                                  /* windows in chunk (1..2) */
        if (pw > 2U) {
            pw = 2U;
        }
        for (uint32_t lw = 0; lw < pw; lw++) {
            uint32_t w = w0 + c * 2U + lw;
            uint64_t gmOff = (static_cast<uint64_t>(w) * kFractalNum +
                              static_cast<uint64_t>(kf) * kmPerKf) * W4T_FRACTAL_BYTES;
            DataCopy(win[off + lw * W4T_WINDOW_BYTES], x2Global_[gmOff],
                     DataCopyParams{static_cast<uint16_t>(W4T_WINDOW_ROWS), 1, 0,
                                    static_cast<uint16_t>(pw - 1U)});
        }
        off += pw * W4T_WIN_BYTES;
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

    /* ── V6 nibble extraction: ONE whole-batch pass (cnt x 2048 elements) ──
     * V5's companion-mask arithmetic kept verbatim (header V5/V6 notes),
     * bit-identical to the V1..V4 value stream by integer identity instead
     * of by rounding tricks:
     *   t   = b & 0x0F in [0,15];  t8 = b & 0x08 in {0,8};
     *   h4  = (int8)(b & 0xF0) = h<<4 (the int8 reinterpretation keeps the
     *   sign: h in [-8,7]);
     *   valLo = t - 2*t8  == t - 16*floor(t/8);
     *   valHi = h4/16      == floor((16h + l)/16).
     * Stream indexing (V8): the win slot is [k][w][b] k-major (LoadBatch
     * chunk re-strip), element e = k*(cnt*32) + w*32 + b — the extraction is
     * flat/order-agnostic, so it runs UNCHANGED and the val streams inherit
     * the same placement. */
    LocalTensor<int16_t> win16 = win.ReinterpretCast<int16_t>();
    /* V6: the scratch (x0/x1/chh, 4 chunk-units = 64KB) OVERLAYS sBuf — dead
     * during the extraction phase by construction (sBuf's only users are the
     * transpose/copy/Cast phase below, separated from the extraction by
     * PIPE_V barriers; batch bi+1's extraction is ordered after batch bi's
     * gather-Cast by the loop-head PIPE_ALL). */
    LocalTensor<int8_t> s8 = sBuf_.Get<int8_t>();                             /* arena base */
    LocalTensor<int16_t> x0 = s8.ReinterpretCast<int16_t>();                   /* @0 */
    LocalTensor<int8_t> x08 = s8;                                              /* @0 */
    LocalTensor<int16_t> x1 = s8[W4T_CHUNK_BYTES].ReinterpretCast<int16_t>();  /* @16384 */
    LocalTensor<int8_t> x18 = s8[W4T_CHUNK_BYTES];                             /* @16384 */
    LocalTensor<half> chh = s8[2 * W4T_CHUNK_BYTES].ReinterpretCast<half>();   /* @32768 */
    /* value streams: valLo (signed lo values) then valHi (hi values), each
     * W4T_VAL_HALF half; V8: the streams are ceil(cnt/4) consecutive
     * [C=64, HW=pw*32] tiles (chunk base offsets in half == the chunk byte
     * offsets in the win slot), hi picked via the split-point offset. */
    LocalTensor<half> valLo = valBuf_.Get<half>();
    LocalTensor<half> valHi = valBuf_.GetWithOffset<half>(W4T_VAL_HALF, W4T_VAL_HALF * sizeof(half));

    /* V6: ONE whole-batch pass (cnt x 2048 <= 16384 elements) instead of cnt
     * window-sized passes — the chunk loop is gone. Scratch offsets stay at
     * their full-batch layout; a partial batch just runs a smaller calcount. */
    const uint32_t ce = cnt * W4T_WIN_BYTES;   /* chunk = whole batch: elements (bytes/halfs) */
    const uint32_t rep = ce / 256U;            /* And repeats: 128 int16 per repeat (8..64) */
    const uint32_t w16 = winSlot / 2U;         /* int16 element base inside the win slot */

    /* 1) three nibble-field Ands. And #0 (t) and And #1 (t8) write
     * disjoint dsts — issued back-to-back, no interleaved barrier
     * (mask reused with src1RepStride=0, same repeat form as V5 but with
     * rep x 128 int16 = the whole batch's int16 window view). */
    And(x0, win16[w16], maskBuf_.Get<int16_t>(), 128, rep, {1, 1, 1, 8, 8, 0});
    And(x1, win16[w16], mask08Buf_.Get<int16_t>(), 128, rep, {1, 1, 1, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    /* 2) V6: Cast t DIRECTLY into the valLo stream slice (hlo stager dropped
     * — the in-place Add below consumes it there) and t8 into chh; disjoint
     * dsts, back-to-back. */
    Cast(valLo, x08, RoundMode::CAST_NONE, ce);
    Cast(chh, x18, RoundMode::CAST_NONE, ce);
    PipeBarrier<PIPE_V>();
    /* 3) hi nibble: And #2 reuses x0 (WAR-safe — its consumer Cast above
     * is separated by a barrier), the int8 view of &0xF0F0 yields h<<4
     * signed, Cast -> half, then one exact /16 straight into valHi. */
    And(x0, win16[w16], maskF0Buf_.Get<int16_t>(), 128, rep, {1, 1, 1, 8, 8, 0});
    PipeBarrier<PIPE_V>();
    Cast(valHi, x08, RoundMode::CAST_NONE, ce);
    PipeBarrier<PIPE_V>();
    /* 4) signed fix for lo: t8 in {0,8} -> -2*t8 in {0,-16} (exact in
     * place), then t + (-16|0) == t - 16*floor(t/8). The Add runs IN PLACE
     * (valLo already holds exactly V5's hlo = Cast(t); dst==src1 elementwise
     * aliasing, the same execution model as the in-place Muls). Independent
     * of the valHi Muls — issued back-to-back. */
    Muls(chh, chh, static_cast<half>(-2.0), ce);
    Muls(valHi, valHi, static_cast<half>(0.0625), ce);
    PipeBarrier<PIPE_V>();
    Add(valLo, valLo, chh, ce);
    /* trailing PIPE_V: RAW on valLo/valHi for the transposes below AND the
     * WAR handover of the sBuf scratch overlay (x0/x1/chh) to the S dst. */
    PipeBarrier<PIPE_V>();

    /* 5) transpose + interleave (V8): chunk-merged hardware transposes. The
     * win slot arrived in [k][w][b] k-major order, so a <=2-window chunk's
     * valLo slice IS a dense [C=64, HW=pw*32] row-major tile after the flat
     * extraction; ONE Transpose(NCHW2NHWC) emits E = [E_w0 | E_w1] —
     * row (w*32+b) = E_w[b*64+k] = valLo[k*(pw*32) + w*32 + b], the even S
     * rows of pw windows, contiguous. valHi likewise (odd rows). The S row
     * interleave then needs ONE strided copy per chunk per side: even S rows
     * of pw consecutive windows sit at a uniform 256B period (128B row +
     * 128B gap, window boundary included — consecutive S windows are 8192B
     * apart and w's last even row ends 128B before w+1's first), so
     * {pw*32, 4, 0, 4} covers the whole chunk. Pure bit moves: S is
     * bit-identical to V7's S per window. Staging keeps V7's structure: E and
     * H live BACK-TO-BACK inside the dead winBuf slot (extraction done,
     * PIPE_V-joined; next LoadBatch of this slot is 2 batches away behind the
     * loop-head PIPE_ALL) so T(E)/T(H) issue back-to-back on disjoint dsts —
     * the V pipe overlaps their execution, which board measurement shows is
     * the binding term (issue-count reductions alone did not pay: a 4-window
     * chunk variant with serialized E/H staging ran T2 +7.8% and a frac-slot
     * H staging whose guard re-serialized against the MTE2 prefetch ran the
     * cnt=1 shape +4%). Chunk width 2 (HW=64) halves both the transpose and
     * the copy issue counts vs V7 per chunk WITHOUT enlarging the v4dtrans
     * tile past the board-proven HW<=64. Hazard audit per chunk: T(E)/T(H)
     * disjoint — back-to-back; T->C joined by the chunk PIPE_V; C(chunk c)
     * -> T(chunk c+1, same staging) joined by the chunk's trailing PIPE_V. */
    LocalTensor<half> s = sBuf_.Get<half>();
    LocalTensor<half> winH = win.ReinterpretCast<half>();
    LocalTensor<uint8_t> tmpUnused = maskBuf_.Get<uint8_t>(); /* NCHW path ignores it */
    const uint32_t stg = winSlot / 2U;           /* half elems: [E | H] pair in the dead slot */
    uint32_t vOff = 0;                            /* chunk base: half elems in val == byte off in win */
    for (uint32_t c = 0; c * 2U < cnt; c++) {
        uint32_t pw = cnt - c * 2U;               /* windows in this chunk (1..2) */
        if (pw > 2U) {
            pw = 2U;
        }
        const TransposeParamsExt tp{1, 64, static_cast<uint16_t>(pw * 4U), 8,
                                    TransposeType::TRANSPOSE_NCHW2NHWC};   /* HW = pw*32 */
        LocalTensor<half> e = winH[stg];
        LocalTensor<half> h = winH[stg + pw * 2048U];
        Transpose(e, valLo[vOff], tmpUnused, tp);
        Transpose(h, valHi[vOff], tmpUnused, tp);
        PipeBarrier<PIPE_V>();
        DataCopy(s[c * 2U * 4096U], e, DataCopyParams{static_cast<uint16_t>(pw * 32U), 4, 0, 4});
        DataCopy(s[c * 2U * 4096U + 64U], h, DataCopyParams{static_cast<uint16_t>(pw * 32U), 4, 0, 4});
        PipeBarrier<PIPE_V>();
        vOff += pw * W4T_WIN_BYTES;
    }

    /* fracBuf slot reuse guard (V7 position, unchanged): the previous MTE3
     * reading THIS slot (batch bi-2) must have finished before this batch's
     * Cast overwrites it. The barrier waits for all prior MTE3 sets
     * (V2-verified PIPE_MTE3 + PIPE_ALL pattern), so both slot flags can be
     * cleared. */
    if (mte3SlotInFlight_[slot]) {
        PipeBarrier<PIPE_MTE3>();
        PipeBarrier<PIPE_ALL>();
        mte3SlotInFlight_[0] = false;
        mte3SlotInFlight_[1] = false;
    }

    /* 6) I4ZN pack (V8): S and fracI4 are BOTH contiguous across the whole
     * batch (window w at s[w*4096] half / fracI4[fracSlotI4 + w*4096]
     * int4b_t, 4-bit granularity, same rule as V1), so the per-window Cast
     * merges into flat calls capped at the V6-proven 16384 calcount — the
     * identical flat value stream, fewer issue units. */
    LocalTensor<int8_t> frac = fracBuf_.Get<int8_t>();
    LocalTensor<int4b_t> fracI4 = frac.ReinterpretCast<int4b_t>();
    const uint32_t fracSlotI4 = fracSlot * 2;   /* int4b_t elements: 2 per byte */
    const uint32_t totalI4 = cnt * 4096U;       /* int4b_t elements (2048B per window) */
    for (uint32_t o = 0; o < totalI4; o += 16384U) {
        uint32_t cc = totalI4 - o;
        if (cc > 16384U) {
            cc = 16384U;
        }
        Cast(fracI4[fracSlotI4 + o], s[o], RoundMode::CAST_NONE, cc);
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

    /* ── MTE2: GM -> UB, ONE linear 2KB window span (V9 NZ input): window
     * (kf, w) = fractals (nm=w, km=4kf..4kf+3) at ((w * K1) + 4kf) * 512 —
     * srcStride=0 consecutive blocks, plain linear copy. ── */
    uint64_t gmOff = (static_cast<uint64_t>(w) * (kSize_ / W4T_K_IN_NZ_FRACTAL) +
                      static_cast<uint64_t>(kf) * 4U) * W4T_FRACTAL_BYTES;
    DataCopy(win, x2Global_[gmOff], DataCopyParams{static_cast<uint16_t>(W4T_WINDOW_ROWS), 1, 0, 0});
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
