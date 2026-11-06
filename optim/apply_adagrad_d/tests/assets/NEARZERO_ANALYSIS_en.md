# ApplyAdagradD FP32 near-zero failure analysis

## Conclusion

`apply_adagrad_d_nearzero_fixed` is a **deterministic** near-zero case, not a
random-stream artifact:

- Inputs: `var=1.0`, `accum=0.0`, `lr=1.0`, `grad∈(0.5,1.0)` (FP32, shape (8,)).
- Math reference: `var_new = 1 - 1*grad/sqrt(0+grad^2) = 1 - sign(grad) = 0`
  (grad>0). An independent FP64 reference is exactly **0.0**.
- Device output: **0.0** for all 8 elements (seed=1 measurement).
- TF ApplyAdagrad golden (FP32): some elements are
  **1.1920928955078125e-07** (1 ULP from FP32 evaluation order); the absolute
  difference from the device is **1.1920929e-07**.
- Criteria:
  - `--compare close`: **PASS** (100%, `isclose` atol covers 1 ULP);
  - `--compare stat_rel_err`: **FAIL**, `mere=0.1875`, `mare=0.5`,
    threshold=`2^-13`. Relative error is ill-conditioned at exact/near zero.

Therefore this is **not a device defect**; the device matches the FP64 truth.
The problem is "1 ULP rounding in the FP32 golden + stat_rel_err applicability
at zero", not an unsupported operator.

## Reproduce

```bash
python3 -m ttk kernel \
  -i optim/apply_adagrad_d/tests/st/arch35/ttk_kernel_apply_adagrad_d.csv \
  -t apply_adagrad_d_nearzero_fixed \
  --plugin optim/apply_adagrad_d/tests \
  --compare stat_rel_err --run 1 --seed 1 \
  --task-prof false --no-memory-check
```

Replace `--compare stat_rel_err` with `--compare close` to get PASS. Repository
CI uses `--compare close`, so this case is stable there.

## Why the criterion was not relaxed

`stat_rel_err` is the standard declared by the current Spec. Switching to
`mix_tolerance/close` only to pass would lower the comparison requirement, which
this PR does not do. The issue is kept as **unresolved**: the precision standard
must decide whether exact/near-zero outputs are exempt from `stat_rel_err`, or a
higher-precision golden with Promote semantics should be used. This PR only keeps
the deterministic regression case and the attribution above.

## Historical comparison (not introduced by this change)

The previous `ApplyAdagradD_ND_float32_IDZJZ4_000006` case in the same CSV also
failed under some random seeds (both old and new references can hit it). This
change uses fixed ranges to reproduce deterministically and avoid seed-picking
objections. Worst point measured: golden=0.0,
device=-1.1920928955078125e-07, abs diff=2.384185791015625e-07 (seed=3 on the old
case), also at the 1-ULP level.
