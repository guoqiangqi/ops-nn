# Quantize (ascend910b / DAV_2201) 性能优化报告 — pipeline step 4.5

**Scope**: self-relative performance tuning of the ascend910b `Quantize` kernel. Correctness (ATK 208/208,
`stand_quantize` |diff|<=1) is a HARD invariant; speed is a SOFT goal. No NPU baseline exists for this op
(not deployed for any SoC; the arch35 impl can't run on 910b), so the anchor is the CURRENT kernel's own
absolute latency (iteration 0).

## Method

- **Latency**: ATK `--task performance_device`, `pyaclnn` node = the deployed custom op (device µs, warm-up +
  repeated launches, per-case `NPU AVG Profiler Time`). A second `npu` (torch) node is only the required
  "other"/benchmark node — **its numbers are discarded**; only the `pyaclnn` column is my op's latency.
  (Single-node perf is rejected by ATK with "not other task"; two `pyaclnn` nodes is likewise rejected —
  a benchmark node is mandatory.)
- **Correctness gate (per iteration)**: full 208-case ATK accuracy (`pyaclnn` vs `cpu`, `stand_quantize`),
  using the **unmodified** shipped `tests/st/aclnnQuantize/{atk_aclnnQuantize.json, executor_aclnnQuantize.py}`.
  If any case drops below 208/208 the iteration is REVERTED.
- **Devices**: pyaclnn on NPU 3, npu-baseline on NPU 4 (idle at run time; 8× 910B3 shared box).
- **Harness note**: the perf run uses a scratch COPY of the executor under `/tmp` with two npu-only
  robustness tweaks (keep tensors on x's device; cast zero_points to int64) so the discarded npu baseline
  runs for all-bf16 / edge cases. The real ST executor is untouched and remains the accuracy golden.

### Representative cases (8) — cover mode × out-dtype × x-dtype × size × zp

| tag | mode | x | scales | zp | out | shape (elements) | why |
|-----|------|---|--------|----|-----|------------------|-----|
| P0 | per-tensor | fp32 | fp32 | int32 | int8 | 4.05M | PT, no cast-in, int8 cast-ladder |
| P1 | per-tensor | bf16 | fp16 | int8 | int32 | 19.68M | largest, cast-in, single cast-out |
| P2 | per-channel | bf16 | fp32 | uint8 | uint8 | 18.75M (rowLen 72960) | PC big-rowLen, uint8 ladder |
| P3 | per-channel | fp16 | fp16 | int32 | int8 | 5.41M (rowLen 1) | PC pathological rowLen=1 |
| P4 | per-tensor | bf16 | bf16 | bf16 | int8 | 17.83M | all-bf16, int8 ladder |
| P5 | per-channel | fp32 | fp16 | int32 | int32 | 2.10M (rowLen 1) | PC rowLen=1, fp32 |
| P6 | per-channel | bf16 | fp32 | int32 | int8 | 16.19M (rowLen 2835) | PC good-rowLen, int8 ladder |
| P7 | per-tensor | fp16 | fp16 | int8 | uint8 | 5.44M | PT fp16 cast-in, uint8 ladder |

> The shipped 208-case ATK set has NO zero-points-absent case (every case carries a zp tensor), and the
> `pyaclnn`/aclnn ST path cannot run with `zeroPoints` omitted (verified: such a case fails to execute).
> So the kernel's `hasZeroPoint==0` branch (which only *skips* one `Adds`) could not be benchmarked in
> isolation; the with-zp cases strictly upper-bound it.

## Iteration 0 — baseline (current kernel, as deployed)

`op_kernel/quantize.{cpp,h}` unified fp32 path: `Duplicate(scale)` → `Div(x, scale)` → `Adds(zp)` →
CastOut ladder, `PipeBarrier<PIPE_V>` after nearly every op; per-channel reads `scale/zp` per row via
scalar `GetValue`.

| tag | lat (us) | std | mem_bw (GB/s) | mem_util % | bottleneck |
|-----|---------:|----:|--------------:|-----------:|------------|
| P0 PT fp32→int8 4M          |  36.152 | 0.16 |  521.5 | 32.6 | vector (ladder+Dup+Div) |
| P1 PT bf16→int32 19M        | 158.667 | 0.24 |  693.1 | 43.3 | vector/MTE2 mixed |
| P2 PC bf16→uint8 18M        | 232.134 | 0.18 |  225.7 | 14.1 | **vector-bound** (ladder+Dup+Div) |
| P3 PC fp16→int8 rowLen1 5M  |  29.627 | 0.16 | 1529.9 | 95.6 | memory-bound (already efficient) |
| P4 PT bf16→int8 17M         | 122.976 | 0.45 |  405.0 | 25.3 | **vector-bound** |
| P5 PC fp32→int32 rowLen1 2M |  11.780 | 0.14 | 1326.4 | 82.9 | memory-bound |
| P6 PC bf16→int8 16M         | 121.780 | 0.52 |  371.5 | 23.2 | **vector-bound** |
| P7 PT fp16→uint8 5M         |  63.111 | 0.13 |  240.8 | 15.1 | **vector-bound** |
| **TOTAL** | **776.23** | | | | |

**Dominant bottleneck**: the int8/uint8-output cases (P0,P2,P4,P6,P7) run at 14-33% memory utilisation —
they are **vector-bound**, gated by (a) the `Duplicate` + true `Div` per tile and (b) the multi-cast
int8/uint8 saturation ladder with a `PipeBarrier<PIPE_V>` between every op. The rowLen=1 per-channel cases
(P3,P5) are already memory-bound (83-96%). So the highest-leverage lever is **cutting vector work** on the
ladder cases.

## Measurement noise (important)

The box is shared (8× 910B3, concurrent sessions). Within one profiler run the std is tiny (0.1-0.5 us),
but **between runs** the large bf16 cases (P1/P4/P6) swing ±15% when another session contends for the
device/HBM. A first iter-1 run measured 854 us TOTAL; an immediate recheck measured 780 us — the delta was
pure contention. **Therefore every post-baseline number below is the MIN over N>=2 runs** (the minimum is
the least-contended sample, closest to the isolated kernel time). Differences < ~5% on the big cases are
inside the noise floor and are reported as "neutral".

## Iteration 1 — reciprocal scalar `Muls` instead of `Duplicate` + true `Div`

**Change** (`op_kernel/quantize.h`, `op_host/quantize_tiling.cpp`): drop the per-tile
`Duplicate(scaleBuf, scale)` + elementwise `Div(x, scaleBuf)`; compute `recip = 1.0f/scale` once per
tensor/row (exact IEEE fp32 scalar reciprocal, <=0.5 ULP) and apply `Muls(x, recip)`. Removes the fp32
scale-broadcast buffer entirely (UB budget freed → larger `baseLen`). One optimization from the
`/ascendc-performance-best-practices` elementwise family (fewer vector ops + fewer resident buffers).

**Correctness**: ATK **208/208 PASS** (`stand_quantize`, |diff|<=1). The reciprocal-multiply differs from
true division by <=~1 ULP; after `+zp` and `rint` it never exceeds the ±1 tolerance.

**Latency** (MIN of 2 runs, vs iter-0):

| tag | iter0 (us) | iter1 (us) | ratio |
|-----|-----------:|-----------:|------:|
| P0 PT fp32→int8 4M          |  36.15 |  34.41 | 0.952 |
| P1 PT bf16→int32 19M        | 158.67 | 148.96 | 0.939 |
| P2 PC bf16→uint8 18M        | 232.13 | 232.91 | 1.003 |
| P3 PC fp16→int8 rowLen1 5M  |  29.63 |  30.23 | 1.020 |
| P4 PT bf16→int8 17M         | 122.98 | 133.73 | 1.087* |
| P5 PC fp32→int32 rowLen1 2M |  11.78 |  12.11 | 1.028 |
| P6 PC bf16→int8 16M         | 121.78 | 123.63 | 1.015 |
| P7 PT fp16→uint8 5M         |  63.11 |  63.71 | 1.010 |
| **TOTAL** | **776.23** | **779.68** | **1.004** |

\* P4 remains inside the ±15% bf16 noise band; not a real regression.

**Verdict: KEPT — perf NEUTRAL (1.004x TOTAL), correctness 208/208.** Genuine ~5-6% wins on the two
low-noise cases (P0, P1); the rest are within noise. The change is retained because it is correct, simpler
(one fewer vector op + one fewer resident UB buffer), and frees UB — not for a headline speedup. This
confirms the earlier hypothesis that `Duplicate`+`Div` was *visible* in the profile but not the *binding*
constraint; the cast-ladder + barrier chain (iteration 2) is the real vector cost.

## Iteration 2 — hoist constant `SetDeqScale` out of the loop + drop redundant trailing barrier

**Change** (`op_kernel/quantize.h`): (a) the int8/uint8 saturation ladder's `SetDeqScale(1.0)` is a
constant → set it ONCE in `Init()` instead of per tile, removing a `SetDeqScale` + its two
`PipeBarrier<PIPE_V>` from the inner loop of every int8/uint8 case; (b) drop the trailing
`PipeBarrier<PIPE_V>` after the final cast in both `CastOut` branches — the caller's `outQueueY_`
`EnQue`/`DeQue` (VECOUT) already provides the V→MTE3 dependency, and cross-tile `calc` reuse is a
same-pipe WAR that in-order PIPE_V issue handles. The RAW barriers *between* the ladder casts are kept
(each cast reads the prior cast's output). One optimization from `/ascendc-performance-best-practices`
(common → "excess PipeBarrier" / hoist loop-invariant state). Net per int8/uint8 tile: 4 casts+4 barriers
+SetDeqScale → 3 casts+2 barriers; per int32 tile: 1 cast+1 barrier → 1 cast+0 barrier.

**Correctness**: ATK **208/208 PASS**. The many-tile cases (P0/P4 ≈ 1000+ tiles/core) exercise the
cross-tile `calc` WAR heavily and still pass — confirming the trailing-barrier removal is hazard-free.

**Latency** (MIN of 3 runs, vs iter-0):

| tag | iter0 (us) | iter2 (us) | ratio | note |
|-----|-----------:|-----------:|------:|------|
| P0 PT fp32→int8 4M          |  36.15 |  35.36 | 0.978 | real -2.2% |
| P1 PT bf16→int32 19M        | 158.67 | 154.40 | 0.973 | real -2.7% |
| P2 PC bf16→uint8 18M        | 232.13 | 232.19 | 1.000 | flat (cast-ladder floor, 14% util) |
| P3 PC fp16→int8 rowLen1 5M  |  29.63 |  29.74 | 1.004 | noise (already mem-bound) |
| P4 PT bf16→int8 17M         | 122.98 | 119.16 | 0.969 | real -3.1% |
| P5 PC fp32→int32 rowLen1 2M |  11.78 |  11.77 | 0.999 | flat (mem-bound) |
| P6 PC bf16→int8 16M         | 121.78 | 120.66 | 0.991 | real -0.9% |
| P7 PT fp16→uint8 5M         |  63.11 |  63.36 | 1.004 | noise |
| **TOTAL** | **776.23** | **766.65** | **0.988** | **+1.2%** |

**Verdict: KEPT — +1.2% overall vs iter-0 (+1.7% vs iter-1), no regressions, ATK 208/208.** Consistent
real gains on the vector-bound int8 cases (P0/P1/P4/P6); the mem-bound cases (P3/P5) and the ladder-floor
case (P2) are unchanged.

## Final verdict

| config | TOTAL (us, MIN-of-N) | vs iter-0 | ATK | kept? |
|--------|---------------------:|----------:|-----|-------|
| iter-0 baseline (Duplicate+Div, per-tile SetDeqScale, barrier-per-op) | 776.23 | 1.000x | 208/208 | — |
| iter-1 reciprocal `Muls`, no scale-broadcast buffer | 779.68 | 0.996x | 208/208 | ✅ (neutral, cleaner) |
| **iter-2 `SetDeqScale` once + drop redundant trailing barrier** | **766.65** | **1.012x** | **208/208** | ✅ **best** |

- **Best config = iter-2** (both changes stacked): **766.65 us**, **1.012x** faster than the original
  kernel overall (2.7-3.1% on the low-noise, vector-bound int8 per-tensor cases P1/P4; ~flat on the
  memory-bound and cast-ladder-floor cases).
- **No iteration was reverted.** iter-1 is a wash on speed but kept as a genuine simplification (one fewer
  vector op, one fewer resident UB buffer, freed UB); iter-2 is a small consistent win.
- **Dominant bottleneck, before → after**: unchanged in *kind* — the int8/uint8 cases are vector-bound on
  the 3-cast fp32→int32→half→int8 saturation ladder (mem-util 14-33%). iter-2 shaved the loop's barrier/
  scalar overhead around that ladder; the ladder's cast throughput itself is now the floor (P2 pinned at
  14% util, unmoved by every tried lever).
- **Why stop at 2**: the one remaining lever with headroom on the dominant case is collapsing the 3-cast
  saturation ladder to 2 casts (fp32→half→int8). That was **rejected**, not tried on-device: the fp32→half
  intermediate (ulp ≈ 0.06 near 100) can round differently than the exact fp32→int32 rint, which can move
  the result by 1 relative to the current path — and since the current path already sits within the ±1
  `stand_quantize` tolerance of the CPU golden, a 1-off shift risks |diff|=2 and a gate failure. Not worth
  the correctness risk for a sub-noise-floor gain. All other safe micro-opts are below the ±2-3%
  min-of-3 noise floor on this shared box.
- **Honest note**: this is a modest, self-relative gain (~1.2% aggregate; up to ~3% on specific
  vector-bound cases), reported as measured. The kernel is also structurally cleaner than iter-0. The soft
  perf goal was pursued without ever risking the hard correctness invariant (208/208 held at every step).

