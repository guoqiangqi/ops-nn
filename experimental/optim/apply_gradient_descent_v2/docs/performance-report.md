# ApplyGradientDescentV2 — Performance Report (ascend910b / 910B3)

- **Op:** `ApplyGradientDescentV2`, in-place elementwise `var = var - alpha*delta`, fp32 compute,
  dtypes fp16 / fp32 / bf16.
- **Baseline:** there is **no external baseline** — this is a new experimental OpType. All numbers are
  **absolute** kernel latency measured on the NPU with `msprof op` (Task Duration, `--warm-up=10
  --launch-count=5`, mean of 5 samples, all 40 AIV cores). Live-silicon repeatability is ~±3% (DVFS /
  HBM contention), so treat sub-3% deltas as noise.
- **Bottleneck:** MTE2 (GM read). A 3-operand elementwise op reads var + delta and writes var, so the
  read side is 2x the write; `aiv_mte2_ratio` dominates. Large fp32 reaches mte2≈0.98 at ~1.4 TB/s
  aggregate read — the HBM read ceiling for this pattern.

## Baseline latency snapshot (commit 13b0f25e8)

| dtype | elems | latency (us) | dominant pipe (ratio) | agg read BW |
|-------|------:|-------------:|-----------------------|------------:|
| fp32 | 1,048,576  |  9.28 | MTE2 0.76 | 1075 GB/s |
| fp32 | 4,194,304  | 26.08 | MTE2 0.92 | 1357 GB/s |
| fp32 | 16,777,216 | 92.30 | MTE2 0.98 | 1393 GB/s |
| fp16 | 1,048,576  |  7.43 | MTE2 0.58 / scalar 0.53 | 741 GB/s |
| fp16 | 4,194,304  | 15.14 | MTE2 0.83 | 1201 GB/s |
| fp16 | 16,777,216 | 49.06 | MTE2 0.94 | 1350 GB/s |
| bf16 | 1,048,576  |  7.43 | MTE2 0.65 | 746 GB/s |
| bf16 | 4,194,304  | 15.60 | MTE2 0.83 | 1179 GB/s |
| bf16 | 16,777,216 | 50.66 | MTE2 0.93 | 1319 GB/s |
| fp32 | 4,096 (tiny) | 4.53 | scalar 0.61 (overhead-bound) | — |
| fp32 | 1,000,003 (odd) | 9.08 | MTE2 0.73 | 1100 GB/s |

## Per-iteration summary

| iter | change | precision | net effect | kept? |
|------|--------|-----------|-----------|-------|
| 1 | raise MAX_TILE 8192→16256, UB_RESERVE 16384→4096 (bigger UB tiles) | UT max_abs_err=0 | net-zero (±3% noise, mixed signs) — proves op is bandwidth-bound, not overhead-bound | **REVERTED** |
| 2 | `BLOCK_ELEMS` 32→256 (≥512B-aligned per-core read bursts) | UT max_abs_err=0 | large/medium −1…−3.7%; tiny shapes −32% | **KEPT** (a5d09f738) |
| 3 | fuse fp16/bf16 `Muls+Sub`→`Axpy` (fewer vec ops / barriers) | UT max_abs_err=0 | fp16/bf16 −1…−8%; fp32 unchanged | **KEPT** (f831296c9) |

## Final vs baseline (cumulative: iter2 + iter3)

| dtype | elems | baseline (us) | final (us) | delta % | note |
|-------|------:|--------------:|-----------:|--------:|------|
| fp32 | 1M  |  9.28 |  9.29 | +0.1% | at ceiling (noise) |
| fp32 | 4M  | 26.08 | 25.45 | −2.4% | near ceiling |
| fp32 | 16M | 92.30 | 92.37 | +0.1% | **at HBM read ceiling** (mte2 0.98) |
| fp16 | 1M  |  7.43 |  7.15 | −3.7% | Axpy removes compute exposure |
| fp16 | 4M  | 15.14 | 15.00 | −0.9% | |
| fp16 | 16M | 49.06 | 47.80 | −2.6% | approaching ceiling |
| bf16 | 1M  |  7.43 |  6.82 | **−8.2%** | largest gain |
| bf16 | 4M  | 15.60 | 15.04 | −3.6% | |
| bf16 | 16M | 50.66 | 48.30 | −4.7% | |
| fp32 | 4096 (tiny) | 4.53 | 3.06 | **−32.5%** | fewer cores launched (16 vs 40) |
| fp32 | 1000003 (odd) | 9.08 | 9.38 | +3.3% | coarser blocks perturb balance (≈noise) |
| fp16 | 1000003 (odd) | 7.54 | 7.00 | −7.2% | |

## Final verdict

The two accepted changes (512B read-burst alignment + Axpy compute fusion) deliver **~1–8% on fp16/bf16**
and a **~32% tiny-shape** improvement, while **fp32 large stays flat because it already runs at the HBM
read-bandwidth ceiling** (mte2 0.978, ~1.4 TB/s aggregate read). This is an inherently memory-bound
(MTE2) elementwise op: its read traffic (var + delta) is irreducible, so on the large hot path there is
no safe further gain — the residual headroom is HBM bandwidth, not kernel structure. Precision was held
as a hard invariant (kernel UT `max_abs_err=0` at every step; ATK on-NPU accuracy **30/30 PASS** on the
shipped kernel, single_bm/high_precision standard, fp16=2⁻¹⁰ / bf16=2⁻⁷ / fp32=2⁻¹³).
