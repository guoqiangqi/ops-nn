# IndexPutV2 Deterministic Template ST Assets (ttk Plugin)

This directory hosts the ttk test plugin for the IndexPutV2 deterministic global-sort
template, together with two ST case CSVs:

- `tests/st/arch35/ttk_aclnn_index_put_impl_determ_st.csv`: ACLNN path (`ttk aclnn`), 227 cases
- `tests/st/arch35/ttk_kernel_index_put_v2_determ_st.csv`: Kernel path (`ttk kernel`), 224 cases

## Provenance

The cases come from an executed `aclnnIndexPutImpl` ttk campaign result file on
Ascend950PR_958b: 131 cases passed (plain-path precision comparison) and 96 cases record
duplicate-replacement mismatches against the FIRST baseline under non-deterministic
execution. `golden.py` is ported from the supplied reference implementation (FIRST
replacement baseline + FP32-widened accumulation baseline) and materializes deterministic
input data per `pattern` (same/hotspot/negative/alternating/runs/reverse/unique) through
`manifest.json` + `customize_inputs`, keeping the cases reproducible.

## How to Run

```bash
python3 -m ttk aclnn -i index/index_put_v2/tests/st/arch35/ttk_aclnn_index_put_impl_determ_st.csv \
    --plugin-path index/index_put_v2/tests/assets/determ
python3 -m ttk kernel -i index/index_put_v2/tests/st/arch35/ttk_kernel_index_put_v2_determ_st.csv \
    --plugin-path index/index_put_v2/tests/assets/determ
```

## Case Semantics

- ACLNN CSV: 131 cases stay enabled as-is; the 96 duplicate-replacement cases carry
  `attributes.batch_deterministic_level=1` so ttk injects deterministic execution and
  verifies the FIRST path (this PR's new template, or the deterministic chain on other
  platforms).
- Kernel CSV: only the 8 dtypes supported by the op def are kept (int16 exists only in the
  ACLNN list and is dropped). Duplicate replacement and narrow-float (FP16/BF16) repeated
  accumulation require deterministic execution to match the baselines; those cases also
  carry `batch_deterministic_level=1`. Because ttk kernel mode does not inject
  determinism today (only aclnn/e2e do), they are kept with `is_enabled=False` until the
  runner supports it. The remaining 61 cases (duplicate-free replacement, integer
  accumulation with bitwise wrap-around, FP32 accumulation under tolerance) are enabled
  by default.
