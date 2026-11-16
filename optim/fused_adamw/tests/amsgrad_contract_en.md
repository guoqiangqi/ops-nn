# AMSGrad / TensorList contract regressions

These tests complement [#12306](https://gitcode.com/cann/ops-nn/merge_requests/12306) and relate to the
FusedAdamw empty-tensor and optional-list discussions #7887, #7882. They change no production API contract
beyond host-side validation, and no tiling or kernel code.

- With `amsgrad=false`, the unused `maxExpAvgSqsRef` may be absent or an empty list; with `amsgrad=true` a
  valid state matching the parameter list is required.
- The required lists `params`, `grads`, `expAvgs`, `expAvgSqs` and `stateSteps` must be non-empty and of equal
  length. Empty lists, empty tensors and null pointers are constructed separately and are not conflated.
- Only each `stateSteps` tensor is required to hold exactly one element; the valid controls keep multi-element
  optimizer state, FLOAT32/INT64 step tensors and two-parameter lists, so the state is never wrongly reduced to a
  scalar.
- The phase-one tests only call `GetWorkspaceSize`; they do not run the update kernel and do not prove numerical
  correctness.

## Running

On a Linux host with a native CANN SDK and the UT dependencies, from the repository root:

```sh
bash build.sh --opapi -u --ops=fused_adamw --soc=ascend910b -j4
```

Check the 13 unique `L2FusedAdamwAmsgradContractTest.*` GTest cases in the `UT_Test_opapi` log. The existing
op_api test directory is collected automatically by CMake. Repeated log lines do not count as distinct tests.

## Current boundaries

This supplement is no longer test-only: `optim/fused_adamw/op_api/aclnn_fused_adamw.cpp` now enforces the four
contracts that the documentation required and the implementation did not. The tests are the executable form of
those contracts:

| Contract | Before | Now |
| --- | --- | --- |
| Empty `maxExpAvgSqsRef` list with `amsgrad=false` | Count check treated it as a length mismatch and returned `ACLNN_ERR_PARAM_INVALID` | Treated as unused; returns `ACLNN_SUCCESS` |
| Empty `maxExpAvgSqsRef` list with `amsgrad=true` | Passed the count check and failed during dispatch | Rejected on the host, like a null pointer |
| Empty element tensor in a required list (including shape `{0}`) | No check; empty state was accepted | `CheckNotEmptyTensors` rejects it |
| `maxExpAvgSqsRef` shape differs from `paramsRef` | Logged with `OP_LOGE` and execution continued | Returns `ACLNN_ERR_PARAM_INVALID` (the missing `return false` was added) |
| `stateSteps` must hold exactly one element per tensor | No check | `CheckStateStepsShape` rejects multi-element steps |

The change is confined to host-side validation in op_api; tiling, kernel, graph inference and the dispatched
inputs are untouched, so valid inputs keep their previous execution path and invalid inputs are now rejected
before dispatch.

The shipped example `optim/fused_adamw/examples/test_aclnn_fused_adamw.cpp` was also corrected: it built `stateSteps`
with the params shape (`{2,2,2}` / `{2,2}`), which both violated the documented one-element-per-tensor rule and
allocated memory for 8/4 floats while the host data held a single value. The example now uses `scalarShape`.

Verification status, by evidence level: locally only source-level checks were performed (`clang-format 18.1.8
--style=file` shows no unexpected difference, and every expected status code and check ordering was reviewed by
hand). There is **no** native SDK build, no project CI result and no NPU run. Whether the 13 cases pass is
determined by CI's `UT_Test_opapi`. Before merge, native API/tiling CI verification is still required, together
with a check on supported NPU hardware that plain AdamW and AMSGrad perform the expected parameter/momentum
updates and that invalid inputs are not dispatched; that numerical verification has not been performed.
