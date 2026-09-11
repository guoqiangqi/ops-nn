# SwigluGroupQuantV2 implementation record

## M0 baseline

- Repository: `D:\Code\ops-nn`
- Branch: `swiglu-group-quant-v2`
- Audited starting commit: `7a9a76f61d71d27de1a2895178b24ac20bd896c0`
- r2 handoff was read and audited outside the repository. Its extracted directory
  was removed after the audit and is not visible to Git.
- The three pre-existing untracked tests under `activation/swiglu_group/tests/`
  were deleted at the user's request. Tests created for this implementation are
  retained under `activation/swiglu_group_quant_v2/tests/`.

The implemented scheme is the approved independent thin-operator layout:
`activation/swiglu_group_quant_v2/` owns V2 registration, Host, graph, kernel
entry, Torch and tests. Shared computation policies and the reusable single-axis
numerical helpers remain in `activation/swiglu_group_quant/`; V1 is not moved.
Following the later V1-freeze requirement, V2 mode 1 uses the new
`swiglu_mx_quant_v2_perf.h`. The legacy base and scheduler headers are restored
byte-for-byte, so scheduler-source reuse is no longer claimed.

## Build and registration facts

- V1 and V2 each have one operator-local `add_modules_sources` call and one
  OpType. No repository-wide CMake helper or `func.cmake` was changed.
- V2 uses `OPTYPE swiglu_group_quant_v2`, `ACLNNTYPE aclnn`, and an operator-local
  `DEPENDENCIES swiglu_group_quant`. Its OpDef binds
  `opFile/kernelSrc/opInterface = swiglu_group_quant_v2`.
- The V2 kernel entry is explicitly registered as `SwigluGroupQuantV2`; it
  includes V2 policy/common headers and the V2-owned `SwigluMxQuantV2Perf`.
- Generated ACLNN is used. The packaged `libcust_opapi.so` contains exactly one
  `aclnnSwigluGroupQuantV2` and one
  `aclnnSwigluGroupQuantV2GetWorkspaceSize` symbol.
- Packaging generated independent dynamic registrations for
  `SwigluGroupQuant` and `SwigluGroupQuantV2`, plus two V2 ascend950 binary
  objects. Generic build scripts were not modified.

## R0 evidence and V1 isolation

- Baseline `swiglu_mx_quant_perf.h` Git blob:
  `16da1c42021973ad4e943491e6844609bc159c24`.
- Current legacy scheduler Git blob is also
  `16da1c42021973ad4e943491e6844609bc159c24`.
- Baseline and current numerical-base Git blob is
  `7db208c6d980b39f9eea742195250d274addcf83`.
- V1 therefore preserves its original source, allocation order, activation
  helper, `1e-4` amax floor, Cast behavior, public schema, defaults, three-output
  ABI and `SwigluGroupQuantTilingData` layout. V2-specific tiling compatibility
  declarations live in a new header and are not used to create runtime objects.
- `bash build.sh --pkg --soc=ascend950 --ops=swiglu_group_quant` completed on
  A5-234 at commit `566540f41`; later commits touch V2-only common/dual code,
  V2 Host budget, V2 tests and V2 Python dispatch. V1 NPU numerical and
  performance comparison against a pre-R0 binary was not run.

## Interface and parameter mapping

The V2 contract is:

`x, weight?, group_index?, scale? -> y1, mx_scale1, y2, mx_scale2, y_origin`

- `dst_type=36` maps explicitly to E4M3FN; `dst_type_max` must be finite and does
  not replace the E4M3 maximum 448.
- `quant_mode=1` returns only route 1 and does not bind or allocate route-2
  buffers. `quant_mode=5` returns both routes. The r2 handoff used mode 4; it was
  migrated to 5 because mode 4 was subsequently reserved by another mainline
  requirement. The original Golden text remains unchanged.
- `block_size` accepts 0 or 32; `round_scale` must be true; `scale` must be absent.
- `output_origin=true` is rejected; output 5 is a typed `[0]` tensor.
- `alpha`, `bias`, optional FP32 row weight, Clamp enable/disable, exact grouped
  `keep`, and tail rows/columns are passed through the V2 contract. Route-2 scale
  layout follows `GroupedDynamicMxQuantV2`: an unused lane inside a pair is byte
  zero, while complete physical hole rows between groups are left untouched. The
  retained interface attributes are restricted to `dim=-1` and
  `interleaved=false`; other values are rejected by Torch, GE, shape and tiling.
- Grouped eager reads counts to allocate exact `keep`. Grouped Meta/Fake rejects
  the data-dependent shape explicitly; no silent `keep=T` fallback is used.
- The public Python API dispatches through
  `torch.ops.cann_ops_nn.swiglu_group_quant_v2`, preserving Meta/Fake and GE
  visibility, while PrivateUse1 calls the generated ACLNN binding.

## autoFuse / torch.compile

- The training-path autoFuse prerequisite is implemented through the existing
  `Meta` dispatch registration. The five outputs are allocated from symbolic
  input sizes, so `torch.compile(..., backend="aot_eager", fullgraph=True)`
  supports both static shapes and `dynamic=True` for the no-group contract.
- Both quantization modes are covered by an operator-local compile regression.
  On NPU, compiled outputs are compared bit-exactly with eager outputs.
- `group_index` remains outside the compiled Meta contract because `keep` is the
  sum of runtime tensor values. The Meta path rejects it explicitly instead of
  substituting `T` or changing the public output shape.

## P01-P09 status

P01-P09 remain construction decisions from r2, not author-confirmed requirements.

| Item | Implemented construction choice; author confirmation still pending |
|---|---|
| P01 | V2 exposes modes 1 and 5 only; mode 4 was retired after a mainline value collision. |
| P02 | Canonical compute view is `[T, 2H]`; output storage is `[keep, H]`. |
| P03 | B16 activation boundaries and FP32 weighted U are retained. |
| P04 | Grouped physical scale2 layout retains documented group holes and matches the small operator's write policy. |
| P05 | `output_origin=True` is rejected and output 5 is `[0]`. |
| P06 | No-group static graph shape is supported; grouped Meta is rejected. |
| P07 | Kernel registration supports FP16/BF16 to E4M3FN. |
| P08 | Public `dst_type=36` is explicitly mapped to E4M3FN. |
| P09 | Attributes are checked finite and Torch supplies contiguous tensors. |

## Actual UB plan

The tile is 64 rows by 128 columns. Mode 1's V2-owned scheduler uses depth-2
queues. Mode 5 processes one task at a time with depth-1 queues. Route 2 keeps its
two per-column reciprocal vectors in registers, so it has no reciprocal2 UB.

| Buffer | mode 1 worst case (weight) | mode 5 worst case (weight) |
|---|---:|---:|
| A/B input queues | 65,536 | 32,768 |
| FP32 U | 32,768 | 32,768 |
| FP8 output queues | 16,384 | 16,384 |
| scale1 queue | 640 | 320 |
| reciprocal1 | 4,096 | 4,096 |
| scale2 queue | 0 | 256 |
| reciprocal2 | 0 | 0 |
| FP32 weight queue | 512 | 256 |
| guard | 8,192 | 8,192 |
| **total** | **128,128** | **95,040** |

The Host mirrors this calculation and rejects plans exceeding platform UB.

## Golden preservation and adaptations

The original r2 §1.2.1.3 text is preserved verbatim in
`activation/swiglu_group_quant_v2/tests/assets/swiglu_group_quant_v2_golden_original.md`.
Its extracted code SHA-256 is
`919a9a348186b068a9a416c9241694fe8382378d4da8e34600726bc6dc384adb`.

The installed grouped primitive rejects FP32 U, while V2 intentionally supports
FP32 row weights. No cast was inserted to hide this difference: weighted route 1
was compared with `npu_dynamic_mx_quant` on FP32 U, and route 2 was separately
compared with `npu_grouped_dynamic_mx_quant` on the unweighted B16 Golden. The
initial sampled comparisons were bit-exact; the later generalized matrix below
supersedes that limited result.

## Commands and results

```text
python activation/swiglu_group_quant_v2/tests/assets/test_swiglu_group_quant_v2_contract.py
    9 passed

cd activation/swiglu_group_quant_v2/tests/ut/torch_extension
pytest test_swiglu_group_quant_v2_autofuse.py
    validates aot_eager/fullgraph Meta plus NPU mode 1, mode 5 and dynamic shapes

bash build.sh --pkg --soc=ascend950 --ops=swiglu_group_quant
    success; /home/l00947498/swiglu_group_quant_v1_566540f_regression_build.log

bash build.sh --pkg --soc=ascend950 --ops=swiglu_group_quant_v2
    success with the two legacy headers restored to their baseline blobs;
    /tmp/swiglu_v1_frozen_build_r2.log

isolated run-package root: /home/l00947498/CANN/swiglu-v2-v1-frozen
isolated wheel root: /home/l00947498/torch-wheel-0ae3b19
isolated extension cache: /home/l00947498/torch-extensions-0ae3b19
```

NPU validation on A5-234/ascend950:

- Formal packaged Torch API, mode 1 and mode 5: passed.
- Same-input route-1 acceptance (`y1`, `mx_scale1`): bit-exact for base, one-row,
  tail-column + FP32 weight + Clamp, 65-row tail, grouped keep, and BF16 cases.
- Earlier interleaved and non-last-dim device checks passed before the contract was
  narrowed; those modes are no longer present in production code or accepted by
  the public interface.
- Generalized Golden route 1 versus `npu_dynamic_mx_quant`: aligned and tail
  cases are bit-exact. The former H=33/63/65 failures were caused by the final
  unpadded B16 DMA block overwriting pre-zeroed UB lanes which then entered amax;
  V2 now clears those lanes after MTE2 completes.
- Generalized Golden route 2 versus `npu_grouped_dynamic_mx_quant`: all `y2` and
  all valid `mx_scale2` values were bit-exact. Direct A5 tests with output memory
  prefilled by 17/85/170/255 proved that the primitive leaves complete group-hole
  rows untouched and writes byte zero only to an unused lane inside a scale pair;
  V2 now uses the same write policy. The ST Golden's fixed 1.0 hole rows are a
  reference-fill convention, not bytes written by the primitive kernel.
- Route 2 formerly produced intermittent all-column corruption for a group's
  final slab when it contained at most 32 rows. That half slab now quantizes with
  `reciprocal0` before the absent second-half calculation and explicitly writes
  zero to the unused scale lane. Two independent generalized runs each passed
  40/40 cases (`swiglu_group_quant_v2_v1_frozen_precision_{1,2}.log`), covering
  FP16/BF16, H=32/33/63/64/65/96/127/128/129/257, counts, keep, Clamp,
  alpha/bias, and FP32 weight route 1. Weighted route 2 remains without a direct
  small-op comparison because the installed grouped primitive rejects FP32 U;
  no cast was introduced.
- FakeTensor/Meta: passed with all five shapes and dtypes.
- autoFuse prerequisite: `aot_eager` fullgraph passed for mode 1 and mode 5;
  `dynamic=True` passed for `[4,256]` and `[6,384]`, with compiled NPU outputs
  bit-exact against eager.
- TorchAir static graph: passed; all four non-empty outputs were bit-exact with
  eager. The environment required adding the installed CANN
  `python/site-packages` path so GE could import `tbe`.

## M0-M6 status and remaining work

| Milestone | Status |
|---|---|
| M0 | Complete: local source/build audit and Git-clean external handoff handling. |
| M1 | Complete for implemented contract: geometry/group/shape/UB CPU checks pass. |
| M2 | Complete: independent OpType, Host/shape/tiling/kernel, generated ACLNN, Torch and GE package/build verified. |
| M3 | V1 scheduler/base are baseline-exact; V2 has an isolated scheduler and bit-exact route 1. Pre/post-R0 V1 numerical comparison remains unrun. |
| M4 | Dual-axis task and shared route 1 pass NPU primitive and cross-mode bit checks. |
| M5 | Eager, Fake/Meta and TorchAir graph pass the exercised FP16/BF16/layout/shape cases. |
| M6 | Performance profiling/tuning not run. |

Explicitly not run: V1 pre/post-R0 NPU byte comparison, V1 performance regression,
V2 performance profiling, and exhaustive production-shape coverage. CPU checks do
not substitute for the NPU results listed above.
