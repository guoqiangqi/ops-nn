# InplaceUpdate TTK Test-Case Asset MANIFEST (tests/st/arch35)

This directory holds the TTK test-case assets for the InplaceUpdate operator (the Kernel/GEIR routes share the Kernel-form CSV with a compact 17-column header — all-empty and default-sentinel columns are dropped, and the TTK field tables reload absent columns with their defaults, which is behavior-equivalent; the TF route uses the e2e form with 11 columns; supplement_kernel.csv has 18 columns).

## File Inventory

| File | Cases | Type | Description |
|------|-------|------|-------------|
| `ttk_kernel_inplace_update_st.csv` | 85 | Guard set (positive + controlled-rejection witness) | Kernel-route guard set (L0 factor-grid representatives 44 + L1 stratified 35 + L2 per-class representatives 6), execution mode `ttk kernel` |
| `ttk_geir_inplace_update_st.csv` | 27 | Guard set (GEIR projection) | GE-graph-route witness subset, execution mode `ttk geir` |
| `ttk_tf_inplace_update_st.csv` | 20 | Guard set (TF e2e projection) | TF-route e2e guard subset (api_name=`tf.raw_ops.InplaceUpdate`, all 20 cases), execution mode `ttk e2e --provider tf` |
| `supplement_kernel.csv` | 28 | Anti-regression + boundary-controlled supplement | 28 index-boundary positive cases (`bnd_`), execution mode `ttk kernel` |

The companion golden assets are located at `../assets/`: `golden.py` (TestSpec, including the third_party declaration and tolerance) and `golden_invariant_check.py` (golden invariant self-check script).

## supplement_kernel.csv Composition

### Index-boundary controlled cases (28, `bnd_` prefix, fp16/f32 dual dtype, all expected to PASS, bitwise binary_equal)

Operator public semantics: out-of-bounds (including negative) indices are silently skipped; for duplicate indices the last write wins (last-wins). The indices value range of the existing cases is all `(0, n-1)` legal random; the following cases pin the index tensor values via the CSV `attributes` column (TTK tensor-value specification form) to complete the boundary coverage:

| Construction family | indices values (n=6) | Semantics witness |
|---------------------|------------------------|-------------------|
| `bnd_dup_adjacent_{f16,f32}` | `[1, 1]` | Adjacent duplicates, y[1] takes the last v row |
| `bnd_dup_gap_{f16,f32}` | `[1, 2, 1]` | Gapped duplicates, y[1] takes v[2] |
| `bnd_dup_cross_{f16,f32}` | `[2, 1, 2]` | Crossed duplicates, y[2] takes v[2] and y[1] takes v[1] |
| `bnd_dup_all_same_{f16,f32}` | `[0, 0, 0, 0]` | All-identical duplicates, y[0] takes v[3] |
| `bnd_dup_lastwins_k8_{f16,f32}` | `[0,1,5,5,5,2,3,5]`, v rows pinned to 111/222/333 | Large-K explicit last-wins, final value y[5]=row 333 |
| `bnd_oob_full_{f16,f32}` | `[7, 8]` (n+1, n+2) | All out of bounds silently skipped, y == x |
| `bnd_oob_upper_mix_{f16,f32}` | `[5, 6]` (n-1, n) | Upper-bound boundary mix, y[5]=v[0] and 6 skipped |
| `bnd_oob_int32max_{f16,f32}` | `[2147483647]` | INT32_MAX out of bounds silently skipped, y == x |
| `bnd_neg_single_{f16,f32}` | `[-1]` | Negative index silently skipped, y == x |
| `bnd_neg_double_{f16,f32}` | `[-2]` | Non-boundary negative value silently skipped, y == x |
| `bnd_neg_int32min_{f16,f32}` | `[-2147483648]` | INT32_MIN out of bounds silently skipped, y == x |
| `bnd_neg_mixed_{f16,f32}` | `[-1, 0, -7, 2]` | Negative + legal mix, y[0]=v[1] and y[2]=v[3] |
| `bnd_cross_dup_oob_{f16,f32}` | `[1, 1, 9]` | Duplicate + out-of-bound cross, y[1]=v[1] |
| `bnd_cross_dup_neg_{f16,f32}` | `[-1, -1, 2]` | Duplicate + negative cross, y[2]=v[2] |

Related Issue: #7729 (golden third_party reference-ecosystem declaration fix and index-boundary case completion).

Validation-class rejection cases (the original 6 with the `l2_` prefix) have been removed: the same-named rejection semantics are carried by negative HostUT cases invoked directly (`tests/ut/op_host/arch35/test_inplace_update_tiling.cpp` and `tests/ut/op_host/test_inplace_update_infershape.cpp`).

## Execution Conventions

```bash
cd <ops-test-kit>
# kernel / supplement route:
python3 -m ttk kernel -i <CSV in this directory> --plugin <operator>/tests/assets/golden.py \
  --pc=1 --task-prof=false --run 1 --warmup false -d false -b release --seed 42 \
  --no-memory-check --devices 0 -o <output result.csv>
# geir route:
python3 -m ttk geir -i ttk_geir_inplace_update_st.csv -c -b=release \
  --plugin <operator>/tests/assets/golden.py --pc=1 --task-prof=false --run 1 \
  --warmup false --seed 42 --no-memory-check --devices 0 -o <output result.csv>
# tf route (e2e):
python3 -m ttk e2e -i ttk_tf_inplace_update_st.csv --provider tf \
  --plugin <operator>/tests/assets/golden.py --pc=1 --task-prof=false --run 1 \
  --warmup false --seed 42 --no-memory-check --devices 0 -o <output result.csv>
```

- The golden declares `binary_equal` for all dtypes (pure data-movement operator, bitwise zero tolerance); `--compare mixed` is forbidden
- The guard set's remaining 6 `L2_exc_` rows (missing x 4 = graph-chain mandatory-missing domain + constraint_021/022) are expected to be rejected (a non-zero exit code is the normal form; judge per-case by behavior); the other dtype/constraint rejections have been migrated to HostUT
- `bnd_`-prefix cases are all expected to PASS (golden out-of-bound filtering + last-wins bitwise-consistent with the kernel)
- The 20 TF cases are all expected to PASS (the historical 20/20 PASS evidence chain for the e2e TF route is on record)
