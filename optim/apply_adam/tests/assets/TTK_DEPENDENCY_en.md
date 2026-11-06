# TTK dependency for ApplyAdam / ApplyAdamW E2E

This note records the TTK (ops-test-kit) version dependency of
`ttk_e2e_apply_adam_st.csv` / `ttk_e2e_apply_adam_w_st.csv`, plus two framework
issues reproducible with minimal cases.

## Summary

- **Repository CI does not need extra patches**: `scripts/ci/ops_st_test.sh`
  clones the public master of
  `https://gitcode.com/cann/ops-test-kit.git` and runs with
  `--run 1 --compare close`. The E2E cases in this PR pass under that mode.
- **Default multi-run (`--run 3`) and E2E `cross_check` depend on a TTK fix that
  is not public yet.** As of 2026-11-06, public master
  `e860e06c82b7a52465b11c2c2b03c977c07d529f` does not contain it, so these two
  items are **blocked by an external dependency**. `--run 1` must not be used as
  a substitute for default multi-run verification.
- A local patch `0c95a2f` based on `2d9f5af` was used on this machine only. It is
  local, not pushed and not public, and **must not be treated as an installable
  dependency or a public reproduction basis**.

## Two reproducible issues

### 1. out state accumulates across rounds (default multi-run)

Command (public TTK master):

```bash
python3 -m ttk e2e \
  -i optim/apply_adam/tests/st/arch35/ttk_e2e_apply_adam_st.csv \
  -t e2e_npu_apply_adam_fp32_nes1 \
  --plugin optim/apply_adam/tests \
  --compare close --task-prof false --no-memory-check
```

Observed: with the default `--run 3`, all three outputs (`var/m/v`) disagree
with the golden (precision 0%). The torch_npu `.out` schema has no `Tensor(a!)`
write alias, so TTK's `mutable_slots` is empty and warmup/multi-run staging does
not restore the out tensors.

### 2. third_party does not receive the out state (E2E cross_check)

```bash
python3 -m ttk e2e \
  -i optim/apply_adam/tests/st/arch35/ttk_e2e_apply_adam_st.csv \
  -t e2e_npu_apply_adam_fp32_nes1 \
  --plugin optim/apply_adam/tests \
  --config <ttk.conf.yaml with remote.endpoints> \
  --compare cross_check --provider torch --run 1 \
  --task-prof false --no-memory-check
```

Observed: TTK filters the out tensors out as pure outputs, so the E2E provider
gets no `var/m/v`; xpu-server returns 400:

```
npu_apply_adam third_party needs out=(var, m, v) from the .out schema
```

TTK logs `cross_check configured but no third_party output` and the case ends in
`GOLDEN_FAILURE`. This is neither an unsupported operator nor a wrong numeric
reference.

## Required framework fix (for the TTK repository, not this PR)

1. Treat `out` as a written parameter for multi-run staging even without a write
   alias in the schema;
2. clone each element when the mutable slot is a `Tensor[]`;
3. include the `Tensor[] out` state in E2E third_party inputs/names/dtypes.

Local reference patch: `ops-test-kit` `0c95a2f` (based on `2d9f5af`), used for
local verification only and not obtainable.

## How to re-verify

Once a public TTK contains the fix, rerun the same commands:

- default multi-run: drop `--run 1`, expect 2/2 PASS;
- cross_check: keep `--config`, expect 2/2 PASS and a provider execution in the log.

Record the actual TTK commit. Do not replace this with `--run 1` or a monkey patch.
