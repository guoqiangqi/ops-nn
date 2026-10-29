# blockY / batch / effective-length generalization

The A5 regression suite covers block widths 8/16/128 and union widths 8/16/32.
`test_union_sparse_meta_generalization.py` adds 144 seeded NPU cases and 12
scalar/vectorized CPU-golden comparisons. Together with the existing suite,
the installed blockY extension passed 287 tests in 33.31 seconds on 2026-10-29.

The seeded configurations span B1/2/3/17/64/257, H1/2/4, and K1/2/7/31/65/513/1024.
Each configuration runs both seeds 20261029/20261030 and all nine block/union
width combinations. They exercise empty requests, nonuniform query storage,
each optional effective-length combination, random sorted prefixes with
duplicates, zero/full sparse counts, stale request-local KV IDs, poisoned
query padding/unused sparse suffixes, and oversized explicit output capacity.
Every output value and dtype is checked against the CPU golden. K513/K1024 cases
include full-count rows with duplicates, not just large shapes with short valid
prefixes. Scalar/vectorized CPU cross-checks include query slot 31.

```bash
python3 -m pytest -q experimental/index/union_sparse_meta/tests
python3 experimental/index/union_sparse_meta/tests/bench_block_y.py \
  --suite generalization --out generalization_forward.json
python3 experimental/index/union_sparse_meta/tests/bench_block_y.py \
  --suite generalization --reverse --out generalization_reverse.json
```

## What Q / KV mean in the performance suite

For the equal-query cases, total Q is16384 across the batch, so Q per request
is16384/B. Two different KV controls are measured separately:

| Family | Q per request | KV per request | Total KV |
|---|---:|---:|---:|
| `per_request_kv` | 16384/B | 65536 | B*65536 |
| `total_kv` | 16384/B | 65536/B | 65536 |

`cuSqlenQ=[0,Qper,2*Qper,...,16384]` and
`cuSqlenKv=[0,KVper,2*KVper,...,B*KVper]`. These cases omit seqUsed, so effective
lengths equal the corresponding prefix differences. The first family changes
total KV and causal alignment as B increases; the second family changes the
per-request logical-block range and default output U. Neither family isolates
only request-lookup overhead. This operator reads sparse IDs and length metadata,
not a dense packed KV tensor.

For each block width16/128 and union width8/16/32, the performance suite contains:

- B1/8/32/128 for each of the two families above (8 configurations).
- B17 nonuniform packed capacities with Q-only, KV-only, or both effective-length
  tensors (3 configurations). Some requests have zero or sub-block effective KV;
  effective Q can be smaller than the packed request capacity.
- B3 with Q511/513/1025 and KV65535/65537/131073, selecting the last logical
  blocks to exercise right-aligned causal and KV tails (1 configuration).

This gives72 configurations per window. All use H1/K513 and input block IDs
generated in the selected blockY unit. The original45-case suite remains the
default `--suite original`.

Each configuration checks all three complete outputs with an independent CPU
interval formula, and checks the public wrapper against the native results,
before timing. Warmup5/repeat50/three group means are retained in each JSON for
both native calls with preloaded NPU metadata and the public CPU-metadata wrapper.
Compare forward/reverse windows using the median of all six group means. These
event intervals include launch/allocation gaps and are not isolated kernel time
or individual-call p50/p90. CPU-golden D2H checks are outside the timed loops.

New block widths have synthetic validation; the available captured model dump
uses blockY8 and is not reinterpreted as16/128. The block width changes the token
unit of an input ID and may change the selected token budget. These measurements
do not establish model-quality equivalence or end-to-end attention performance.

## Measured results, 2026-10-29

Both 72-case windows passed all full-output comparisons (144/144 executions).
The device was Ascend950PR_9579 physical device 2, CANN 9.2.0-beta.2, conda `wyf`,
using the isolated v2 package and rebuilt wheel from the width-extension report.
The kernel was unchanged while adding these tests. No resident process was
reported on device 2 before testing; other users' work on other devices was left
untouched. These measurements do not claim exclusive use of the whole server.

With total Q16384, K513 and **each request KV65536**, native event-interval ms:

| blockY | unionSize | B1 | B8 | B32 | B128 |
|---:|---:|---:|---:|---:|---:|
| 16 | 8 | 0.83637 | 0.83668 | 0.83631 | 0.83711 |
| 16 | 16 | 0.70354 | 0.70324 | 0.70346 | 0.70178 |
| 16 | 32 | 0.77781 | 0.77805 | 0.77824 | 0.78137 |
| 128 | 8 | 0.60720 | 0.60583 | 0.60728 | 0.61163 |
| 128 | 16 | 0.47145 | 0.47049 | 0.47148 | 0.47433 |
| 128 | 32 | 0.39676 | 0.39463 | 0.39565 | 0.40100 |

In this constructed workload, increasing B did not produce a large native-call
regression at fixed total Q/per-request KV. This is not a claim that arbitrary
ragged batches or actual model indices have the same behavior.

With total Q16384 and **total KV65536**, unionSize8:

| blockY | B1 | B8 | B32 | B128 |
|---:|---:|---:|---:|---:|
| 16 | 0.83607 | 0.35711 | 0.07252 | 0.03316 |
| 128 | 0.60642 | 0.06331 | 0.02157 | 0.02195 |

Here the reduction in per-request block range lowers default U and output size.
For blockY128, U changes 512→64→16→4 and outputs 516.01→64.51→16.13→4.04 MiB.
Public-wrapper times for those cases are 0.67305/0.12356/0.08042/0.09837 ms;
host metadata processing, H2D, allocation and launch costs remain significant
for small native intervals. Do not interpret the B128 result as an attention
end-to-end speedup or a bandwidth-only result.

The [72-case CSV](block_y_generalization_20261029.csv) includes dimensions,
output size, all six native/public-wrapper group means and their medians.
Semicolon-separated sample columns list forward groups 1–3 followed by reverse
groups 1–3. Every `full_output_equal` entry is true. The earlier width-extension
report records the generic-writer comparison and the blockY8 real-dump control,
including its observed union32 increase; those results are not replaced here.
