# ApplyGradientDescentV2 — Performance-Optimization Log (ascend910b)

Bounded perf-tuning loop on the already-working experimental op `ApplyGradientDescentV2`
(`var = var - alpha*delta`, fp32 compute, dtypes fp16/fp32/bf16). Precision was held as a hard
invariant throughout (kernel UT `max_abs_err == 0` vs golden after every rebuild; ATK on-NPU
accuracy re-confirmed at the end). Host: 8x ascend910b (910B3), all 40 AIV cores.

There is **no external baseline** — `ApplyGradientDescentV2` is a new experimental OpType. All figures
are **absolute kernel latency** (`msprof op`, Task Duration, `--warm-up=10 --launch-count=5`, mean of 5).
Runs are on live silicon so ~±3% between repeats is measurement noise (DVFS / HBM contention).

## Baseline profile (starting commit 13b0f25e8)

Classic AscendC TQue double-buffered elementwise: separate VECIN queues for var & delta
(BUFFER_NUM=2), VECOUT queue, +2 dedicated fp32 TBufs for fp16/bf16; MAX_TILE=8192 elems,
block granularity 32 elems, UB_RESERVE=16384.

| dtype | elems | latency (us) | vec | **mte2** | mte3 | scalar | agg read BW |
|-------|-------|-------------:|----:|---------:|-----:|-------:|------------:|
| fp32 | 1M  |  9.28 | 0.12 | 0.76 | 0.20 | 0.35 | 1075 GB/s |
| fp32 | 4M  | 26.08 | 0.14 | 0.92 | 0.29 | 0.23 | 1357 GB/s |
| fp32 | 16M | 92.30 | 0.14 | **0.98** | 0.35 | 0.17 | 1393 GB/s |
| fp16 | 1M  |  7.43 | 0.31 | 0.58 | 0.16 | 0.53 |  741 GB/s |
| fp16 | 4M  | 15.14 | 0.48 | 0.83 | 0.29 | 0.41 | 1201 GB/s |
| fp16 | 16M | 49.06 | 0.54 | 0.94 | 0.34 | 0.37 | 1350 GB/s |
| bf16 | 1M  |  7.43 | 0.34 | 0.65 | 0.16 | 0.46 |  746 GB/s |
| bf16 | 4M  | 15.60 | 0.52 | 0.83 | 0.28 | 0.40 | 1179 GB/s |
| bf16 | 16M | 50.66 | 0.57 | 0.93 | 0.33 | 0.36 | 1319 GB/s |
| fp32 | 4096 (tiny) | 4.53 | 0.02 | 0.48 | 0.06 | 0.61 | overhead-bound |
| fp32 | 1000003 (odd) | 9.08 | 0.12 | 0.73 | 0.20 | 0.41 | 1100 GB/s |

**Dominant bottleneck: MTE2 (GM read).** For a 3-operand elementwise op (read var + read delta,
write var) the read side is 2x the write; `aiv_mte2_ratio` is the top pipe everywhere (0.58–0.98),
`aiv_mte3_ratio` only 0.16–0.35, `aiv_vec_ratio` low. At large fp32 (16M) MTE2 hits **0.978** and
aggregate read peaks at **~1393 GB/s** — essentially the HBM read ceiling for this access pattern.
The read volume (var + delta) is irreducible, so large-fp32 has ~no headroom. The measurable
headroom is at medium sizes and on fp16/bf16, where the extra cast/scalar work keeps MTE2 below
saturation.

## Iteration 1 — right-size the UB tile (REVERTED)

- **Change:** `MAX_TILE` 8192→16256, `UB_RESERVE` 16384→4096, so all dtypes use larger UB tiles
  (fewer loop iterations → less per-tile DataCopy-issue / scalar / sync overhead). Precision-neutral.
- **Precision:** kernel UT PASS, `max_abs_err=0` (fp16/fp32/bf16).
- **Result:** net-zero. All shapes within ±3% of baseline with mixed signs (fp32 4M -2.1%,
  fp16 4M +2.2%, bf16 16M -2.3%, fp16 16M +0.4%). One noisy fp32-1M outlier (min 9.6/max 15.8).
- **Decision: REVERT.** The profile proves the op is *bandwidth*-bound, not per-tile-overhead-bound —
  the baseline tiles were already large enough (16–30 KB bursts) that MTE2 was already saturated;
  growing them changes nothing. Reverted the tiling constants to baseline. (Confirms the "raise
  MAX_TILE" candidate lever is off-target for this op.)

## Iteration 2 — 512B-align the per-core partition (KEPT) → commit a5d09f738

- **Change:** per-core distribution block `BLOCK_ELEMS` 32→256, so every core's GM region starts on a
  ≥512B boundary (fp32 1024B, fp16/bf16 512B) — the alignment MTE2 prefers for full-width read bursts.
  Pure host-side partition change; the kernel already consumes `tiling.blockElems` dynamically.
- **Precision:** kernel UT PASS `max_abs_err=0`; ophost tiling UT PASS.
- **Result vs baseline:** consistent small gain on large/medium shapes — fp32 4M -2.5%, bf16 4M -2.1%,
  bf16 16M -3.7%, fp16 16M -1.0%, fp32 16M -0.9%. Large-shape gains are small precisely because those
  cases are already at the memory ceiling. Bonus: **tiny shapes -32%** (fp32 4096: 4.53→3.09 us) — for
  n<40*256 fewer cores are launched (16 vs 40), cutting launch/sync overhead on overhead-bound shapes.
- **Decision: KEEP.** Precision-safe, directionally consistent gain, better-aligned design, plus a real
  tiny-shape win. (Trade-off: coarser blocks slightly perturb load balance on odd medium fp32 shapes —
  fp32 1000003 within noise.)

## Iteration 3 — fuse the fp16/bf16 compute with Axpy (KEPT) → commit f831296c9

- **Change:** on the 2-byte path, replace `Muls + PipeBarrier + Sub` with a single
  `Axpy(varF32, deltaF32, -alpha)` = `deltaF32*(-alpha) + varF32` = `var - alpha*delta`
  (one fewer vector op, one fewer barrier). Targets the residual fp16/bf16 compute exposure: at 4M
  those cases sat at mte2≈0.84 (MTE2 idle ~16%), the cast/compute chain stalling the read buffers.
  fp32 left as-is (already MTE2-saturated; an Axpy rewrite there needs an extra copy → no gain).
- **Precision:** kernel UT PASS `max_abs_err=0` for all three dtypes (Axpy MAC is bit-exact vs Muls+Sub).
- **Result vs baseline (cumulative, on top of iter2):** fp16/bf16 improve as intended and `vec_ratio`
  drops (0.55→0.45) while `mte2_ratio` edges up — MTE2 runs more continuously:
  bf16 1M -8.2%, fp16 1M -3.7%, bf16 16M -4.7%, bf16 4M -3.6%, fp16 16M -2.6%, fp16 4M -0.9%,
  fp16 1000003 -7.2%. fp32 unchanged (flat, ±0.1% noise).
- **Decision: KEEP.** Precision exact, real fp16/bf16 gains (largest where compute exposure mattered
  most — 1M — and diminishing toward the ceiling at 16M).

## Final verdict

Two accepted iterations (512B alignment + Axpy fusion). Cumulative vs baseline:

- **fp32 large (4–16M):** flat (±0.1–2.4%) — **at the HBM read ceiling** (mte2 0.98, ~1400 GB/s agg read).
- **fp16/bf16:** ~1–8% faster (biggest at small/medium; shrinking toward the ceiling at 16M).
- **tiny shapes:** ~32% faster (better core-count sizing).
- **precision:** invariant held — kernel UT `max_abs_err=0` at every step; ATK on-NPU 30/30 PASS on the
  shipped kernel at the same standard.

**Honest ceiling statement:** this is a memory-bound (MTE2 read) elementwise op. Its read traffic
(var + delta) is irreducible, and at large fp32 it already runs at the HBM read-bandwidth ceiling
(~1.4 TB/s aggregate, mte2 0.98) — no safe further gain there. The realized gains come from (a) removing
compute exposure so MTE2 runs more continuously on the 2-byte path and (b) aligning read bursts and
right-sizing core count. Iteration 1 (bigger tiles) was correctly rejected as off-target. Stopping after
3 iterations with the two evidence-backed, precision-safe changes accepted; remaining headroom on the
large hot path is bounded by HBM bandwidth, not by kernel structure.
