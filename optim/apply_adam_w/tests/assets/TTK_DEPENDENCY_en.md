# TTK dependency for ApplyAdamW E2E

`ttk_e2e_apply_adam_w_st.csv` shares the same TTK behavior as the ApplyAdam E2E
cases:

- Repository CI (public TTK master + `--run 1 --compare close`) does not need an
  extra patch;
- default multi-run `--run 3` and E2E `cross_check` depend on a TTK fix that is
  not public yet (out state reset across rounds and `Tensor[] out` passed to
  third_party), and are blocked by an external dependency;
- local patch `ops-test-kit 0c95a2f` (based on `2d9f5af`) is local-only and not
  obtainable; it must not be treated as an installable dependency.

For the full note, minimal repro commands and expected behavior, see
[`optim/apply_adam/tests/assets/TTK_DEPENDENCY_en.md`](../../../apply_adam/tests/assets/TTK_DEPENDENCY_en.md).

ApplyAdamW-specific note: the seven scalars in `apply_adam_w_def.cpp` use the
same `dataType` as `var/m/v`, so the bf16/fp16 entry consumes scalars rounded to
the tensor dtype. Both the E2E golden and the third_party provider reproduce
this with `_scalar_like_state`; the FP32 path is unchanged.
