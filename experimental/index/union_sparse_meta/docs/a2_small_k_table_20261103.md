# Bounded A2 small-K table specialization

Implementation commit: `4da3508a64dbe6e0706da98e1aa66b3d50e13844`.
Base: `4b74c3a41d5a2db5518b66590326a38db126900b`.

Only Y128/W8/K16 and host maxLogicalBlocks <= 128 select key216.
The shared SIMD template appends SmallK=false; old instances keep their
existing behavior. SmallK uses TableFast -> CompactTable -> Flush and excludes
vector proposal dispatch at compile time. Host and kernel agree on legacy
32-row/window128 (16KiB) input and two 32KiB output buffers. Table, rounded
guard and bitmap read ranges are initialized. There is no new pipeline,
workspace, public tiling layout, or A5 backend change.

## Measured performance

Synthetic H1/B1/Q=KV16384, G2048/U128, all counts16. These are same-shape
inputs, not an actual Y128 model dump. Random seed20261103; sorted IDs may
repeat. Overlap shares16 distinct IDs within each group of8 query rows.

Formal event includes launch and output allocation. Each window uses
warmup5/repeat50/3 groups on idle A2 physical1, with one FD9 lock for the
whole A/B window. Values below are the three measured groups, in us.

| Input/window | Base | Candidate |
|---|---|---|
| random/base then candidate | 1031.36,1034.89,1032.82 | 510.14,515.97,513.31 |
| random/candidate then base | 1031.08,1033.53,1035.89 | 509.30,515.18,514.29 |
| overlap/base then candidate | 865.42,868.73,870.27 | 440.80,446.04,445.56 |
| overlap/candidate then base | 865.25,869.56,868.00 | 440.92,446.45,446.27 |

Random median latency drops50.24-50.30%; overlap drops48.59-48.71%.
Both random windows pass max(candidate) < 0.95*min(base).
Input tensor SHA256s, concatenating non-None input bytes:

- random: `c3c297c546e7fe8ec745d9317f5ed8036c93e41f8fa669af894e672a4b948203`
- overlap: `25af50547af1d36daef0e6085a0c937936d89fdb84c5b0489bd0f23c19e2f9c4`

## Focused acceptance

- Each version/window compared all three complete int32 outputs, including
  padding, with an independent reference through wrapper and formal entry.
- One composite H2/G88/L128/U136 fixture covers multiple requests including
  empty requests, independent effective lengths, partial groups, zero/single
  active rows, invalid/duplicate IDs, negative causalBase, KV tail and explicit
  padding. K16 and K17 fallback pass full wrapper/formal comparisons.
- Frozen key0 and old key108 disassembled instruction-byte SHA256s are identical.
- Separate instrumented build has ENABLE_MSSANITIZER=TRUE; release is FALSE.
  Final memcheck/initcheck/synccheck runs each show one active key216 launch,
  No error detected, and full formal output agreement on idle physical7.
  Initial tool records preceded by an unconfirmed short-lived process were
  retained but excluded from final acceptance; the idle-card reruns passed.
- BasicInfo and PipeUtilization each have valid CSV, DeviceProf and duration
  data; actual dumped kernel SHA matches the selected installation.
  BasicInfo kernel1037.420 -> 513.340us,40blocks,1800MHz. Independent pipe
  capture1035.560 -> 514.740us. Mean per-core scalar active time896.959 ->
  364.183us; vector58.529 -> 77.190us. This is consistent with reducing tree
  scalar work, but pipe times overlap and cannot be added as a time breakdown.

Release kernel SHA256:
`b30c653c82771f17124ae1967357bdccf0249091e8fcc4bf4450272049cd8483`.
Tiling SHA256:
`2318feba690ceeecaad71de258e7c2de188197736e56b54d930dc3d5e4df916c`.

## Evidence limits

The supplied model profiling has the same tensor shapes, but does not expose
IDs, counts, actual effective lengths, or which optional seqUsed input exists.
The measured synthetic inputs assume effectiveQ=KV16384. The model's actual
maxLogicalBlocks must be <=128 to select key216. No strict reproduction of
its A5 kernel75.846-81.593us or64-block launch is established by this work.
Historical A5 same-input formal measurements were about86us for random and
75us for overlap; A2 remains slower. Those are historical cross-platform
comparisons, not a new simultaneous A/B measurement.

This commit did not rerun the full suite, real Y8 K512/513 dump, A5, A3,
simulator, or end-to-end model throughput. Earlier evidence belongs to its
recorded source versions. W8 does not exercise bit31; the public bit31
contract is unchanged, without new W32 validation here.
