# SwiGLU grouped quant split implementation record

## M0 baseline and final layout

- Repository: `D:\Code\ops-nn`; branch: `swiglu-group-quant-v2`.
- The r2 handoff was audited outside the repository and is not visible to Git.
- The three unrelated test files identified during M0 were removed as requested;
  tests authored for this change remain in the operator directories.
- The original V1 operator stays in `activation/swiglu_group_quant/`.
- Single-axis extensions are an ACLNN V2 interface of the same OpType
  `SwigluGroupQuant`; there is no second single-axis OpType.
- Dual-axis quantization is the new OpType `SwigluGroupQuantWithDualAxis` in
  `activation/swiglu_group_quant_with_dual_axis/`.
- No repository-wide CMake helper or `func.cmake` was changed. Both operator
  directories use the repository's normal dynamic source discovery/package path.

## Interfaces

### Single axis

The legacy Torch schema and `aclnnSwigluGroupQuant` ABI are unchanged. The same
Torch public function accepts `alpha`, `bias`, `dim` and `interleaved` as optional
sentinel arguments. Calls without any new argument use the legacy overload and
legacy ACLNN. Calls specifying any new argument use
`torch.ops.cann_ops_nn.swiglu_group_quant.v2` and generated
`aclnnSwigluGroupQuantV2`.

The V2 overload still returns three outputs:

`x, weight?, group_index?, scale? -> y, y_scale, y_origin`

- `x`: FP16 or BF16; last dimension is `2H`.
- `weight`: optional FP16, BF16 or FP32, `T` elements. FP16/BF16 values remain
  in their declared dtype in UB and are widened exactly to FP32 in VF registers
  before multiplication.
- `group_index`: optional non-empty 1-D INT64 vector in count mode. Its sum is
  the number of leading rows computed; the public three-output shape remains the
  V1 shape based on `T`.
- `scale`: must be absent for V2 mode 1.
- target types: FLOAT8_E4M3FN, FLOAT8_E5M2, FLOAT4_E2M1 and FLOAT4_E1M2, matching
  the V1 mode-1 set. Torch accepts the existing torch/extension dtype codes.
- fixed contract: `quant_mode=1`, `block_size in {0,32}`,
  `round_scale=true`, `output_origin=false`, `dim=-1`, `interleaved=false`.
- Clamp disabled with `clamp_limit=-1`; otherwise it must be finite and positive.
- This overload is forward-only and has no V1 backward registration.

### Dual axis

`SwigluGroupQuantWithDualAxis` has generated `aclnnSwigluGroupQuantWithDualAxis`, a separate Torch
function `swiglu_group_quant_with_dual_axis`, GE converter, Meta/Fake registration, shape,
tiling and kernel entry. It returns:

`x, weight?, group_index?, scale? -> y1, mx_scale1, y2, mx_scale2, y_origin`

It accepts the same input and weight dtypes and numerical attributes as single-axis V2, but
only `dst_type=FLOAT8_E4M3FN` and `quant_mode=5`. The updated Golden makes
`group_index` a cumsum vector used only to partition the second quantization
route. SwiGLU, optional row weight, route 1 and both quantized outputs always
cover all `T` rows. With `G=group_index.numel()`, the exact output shapes are:

- `y1`, `y2`: `[T,H]`;
- `mx_scale1`: `[T,ceil(H/64),2]`;
- grouped `mx_scale2`: `[floor(T/64) + G,H,2]`;
- non-grouped `mx_scale2`: `[ceil(T/64),H,2]`;
- `y_origin`: `[0]`.

When present, cumsum endpoints must be non-negative and non-decreasing, and the
last endpoint must equal `T`; repeated endpoints represent empty groups.
`group_index=None` is supported and selects the
non-grouped route. An empty tensor is rejected. Output shapes no longer depend
on group tensor values, so Meta/Fake supports a non-null group tensor.

## Registration and build facts

- `SwigluGroupQuant` has one `OP_ADD`; Version(1) retains its old attributes and
  Version(2) appends the four new attributes. The internal `dim=-2` schema default
  is a legacy-dispatch sentinel; V2 frontends explicitly pass their public
  `dim=-1`. Tiling key `5000` is explicitly bound by the existing
  `SwigluGroupQuant` kernel entry.
- `SwigluGroupQuantWithDualAxis` has its own `REG_OP`, `OP_ADD`, shape/tiling and explicit
  kernel entry. It reuses computation headers, not the public single-axis operator.
- Fresh isolated packaging on A5-222 exports one copy of
  `aclnnSwigluGroupQuantWithDualAxis` and its workspace-size function. The
  installed library contains no symbol using the earlier development name.
- The rename-validation command completed successfully:
  `bash build.sh --pkg --soc=ascend950 --ops=swiglu_group_quant_with_dual_axis -j32`.
  Build log: `/home/l00947498/swiglu_dual_axis_rename_build_20260914_r2.log`;
  isolated install root:
  `/home/l00947498/swiglu_validation_20260914/install_dual_axis_name_r1`.

## R0 / V1 isolation evidence

- Frozen `swiglu_mx_quant_perf.h` Git blob:
  `16da1c42021973ad4e943491e6844609bc159c24`.
- Frozen `swiglu_group_quant_base.h` Git blob:
  `7db208c6d980b39f9eea742195250d274addcf83`.
- Neither file is modified. V1 public API, defaults, numerical helpers, amax floor,
  intermediate Casts, TilingData binary layout and kernel ABI are unchanged.
- Because those files were explicitly frozen after the r2 proposal, the new path
  uses `SwigluMxQuantV2Perf` rather than editing the legacy scheduler. This is
  recorded as a deliberate change from the original same-source R0 proposal.

## Numerical implementation and UB

Single V2 and dual route 1 share `PrepareUAndScale1`; dual adds only the grouped
column task. FP8 conversion reuses the existing low-level conversion helper. FP4
uses a V2-only FP32 numerical policy so optional row weights are not silently
cast to the dtype of `x`. Its shared exponent follows the preserved Golden's BF16-rounded amax rule,
and exact input negative zero is canonicalized like the Golden.

With the final `32 x 512` FP8 single-axis tile and FP32 weight, Host plans
250,624 bytes of UB: 131,072 input queues, 65,536 FP32 U, 32,768 output queues,
4,608 scale queue, 8,192 reciprocal scratch, 256 weight queue and 8,192 guard
bytes. The FP4/output-origin row cap is 16; its worst combined FP4 + origin +
weight plan is 187,392 bytes. The dual `64 x 128` task with double-buffered
inputs and FP32 weight plans 128,768 bytes. Host rejects a plan larger than the
platform UB. Single-axis never allocates route-2 resources.

Optional-input dtypes are absent from the packaged `simplifiedKey`. Separate
FP16/BF16/FP32-weight binaries would therefore collide and could dispatch an
FP32 kernel for B16 storage. V2 avoids that packaging hazard with one kernel per
existing x/output tuple: Host writes `weightType` into the V2-only tiling data,
and Kernel selects FP16, BF16 or FP32 loading at runtime. The original 15
single-axis binary entries are unchanged.

## Golden preservation and adaptations

The r2 §1.2.1.3 source text is retained verbatim as
`activation/swiglu_group_quant_with_dual_axis/tests/assets/swiglu_group_quant_v2_golden_original.md`;
its pre/post-rename Git blob is
`0c6462f86041a55ace05a22c31e61f73425f2d43`, and its full-file SHA-256 is
`ddadbbae2b1a117a4b929638a49cc5f9880c92d169ee00922761c154f051e5c0`.

Adaptations are explicit: mode 4 became mode 5 due to mainline allocation; the
five-output operator was renamed to `SwigluGroupQuantWithDualAxis`; the three-output V2
became an overload of `SwigluGroupQuant`; `dim` and `interleaved` were narrowed to
`-1` and `false`; and the single-axis destination set was expanded from the r2
E4-only text to all V1 mode-1 types at the user's direction. P01-P09 remain design
choices pending upstream confirmation, not author-confirmed requirements.

The 2026-09-14 Golden update is applied as a later contract revision without
overwriting the preserved r2 source: SwiGLU no longer filters rows by
`group_index`; the grouped quantization input is already a cumsum endpoint
vector; and route 1 remains the ordinary dynamic MX quantization of all rows.

## Performance tuning on A5-222

All values below are `msprof` AICore task duration, averaged over the last 10
calls after 3 warmups on physical device 1. Each retained candidate was profiled
twice. Comparisons are against the same-device pre-tuning package, not against a
small-operator chain.

| Path and output shape | Baseline (us) | Final two-run mean (us) | Change |
|---|---:|---:|---:|
| single `[512,4096]` | 10.928 | 10.089 | -7.7% |
| single `[2048,4096]` | 26.577 | 25.488 | -4.1% |
| single `[512,16384]` | 30.735 | 27.185 | -11.5% |
| dual `[512,4096]` | 17.507 | 17.261 | -1.4% |
| dual `[2048,4096]` | 40.861 | 39.833 | -2.5% |
| dual `[512,16384]` | 38.556 | 37.078 | -3.8% |

Retained changes are: widen the single-axis tile from 256 to 512 columns while
reducing its row factor to fit the measured UB budget; double-buffer and
prefetch dual input tasks; and dispatch the dual route-2 short-row case outside
VF to `<shortRows=true/false>` implementations so the VF branch is
`if constexpr`.

Rejected punctures were also built and measured: dead-register cleanup was
mixed/noise-level; a global 256-column dual tile improved the smallest case by
about 10% but regressed larger cases by 15-21%; single input prefetch regressed
1.5-6.9%; removing final input-dtype rounding was 5-7% faster but changed 125
precision outputs and some scales; tail-scale batching regressed aligned main
shapes by 3-4%; low-precision U storage regressed 5-8%; and compact reciprocal
storage regressed 7-8%. The last two lost more to Cast/load/store/broadcast
instructions than they saved in UB traffic. None of these rejected changes is
present in the final diff.

## Verification

- Combined ascend950 package build: passed.
- Isolated run-package install: passed at
  `/home/l00947498/CANN/swiglu-weight-runtime`.
- Weight dtype matrix: x FP16/BF16 crossed with weight FP16/BF16/FP32; all four
  single-axis destination types are byte-exact against the Golden/small op, and
  dual route 1 is byte-exact against the corresponding single-axis result.
- Single V2 vs `npu_dynamic_mx_quant`: byte-exact for FP16/BF16 and E4M3, E5M2,
  FP4 E2M1, FP4 E1M2.
- Weighted FP4 randomized Golden: seeds 0-7, FP16/BF16 and both FP4 formats all
  byte-exact, including scale bytes.
- Single/dual route-1 equality before the 2026-09-14 grouping revision:
  byte-exact for FP16/BF16 and aligned/tail columns. This remains historical
  evidence; the revised cumsum contract was tested separately below.
- Legacy public Torch call and direct `.default` overload: output bytes match;
  both stay on the old Host tiling/kernel route.
- Dual route 2 had previously passed the generalized small-op matrix under the
  superseded count-mode adapter. This remains historical evidence only.
- Torch schema, Meta/Fake and `torch.compile(backend="aot_eager", fullgraph=True)`:
  18 tests passed from `/dev/shm` (the repository's top-level `activation` package
  has an unrelated pytest import collision when collected in-place).
- Fresh 2026-09-14 cumsum validation on A5-222: 24 grouped FP16/BF16 cases,
  including aligned/tail columns and repeated endpoints for empty groups, passed
  with 0 differences. `y1`, `mx_scale1`, `y2`, and every defined physical row of
  `mx_scale2` were byte-exact against the actual small-op chain
  `clipped SwiGLU -> npu_dynamic_mx_quant + npu_grouped_dynamic_mx_quant`.
  Undefined complete padding-hole rows from the grouped primitive were excluded.
- Fresh non-group `T=128` validation: all four outputs were byte-exact against
  `npu_dynamic_mx_quant_with_dual_axis`; in particular `mx_scale2` has exactly
  two rows, with no extra padding row for an exact 64-row multiple.
- Fresh ascend950 package build and isolated install passed. Build log:
  `/home/l00947498/swiglu_cumsum_build_20260914_r2.log`; isolated install root:
  `/home/l00947498/swiglu_validation_20260914/install_cumsum_r1`.
- Fresh Torch eager/Meta/autoFuse-targeted suite: 10 tests passed. Fresh Host
  InferShape UT: 6 tests passed. Pure-CPU dual contract: 9 tests passed. Python
  syntax checks passed.
- After the public rename, the fresh A5-222 Torch eager/Meta/Fake/AOT/NPU suite
  again passed 10 tests. The cumsum NPU validation passed 24 grouped cases and
  the non-group `T=128` case with 0 differences. The renamed Host InferShape UT
  passed all 6 tests. Host UT log:
  `/home/l00947498/swiglu_dual_axis_rename_host_ut_20260914_r1.log`.
- Final A5-222 regression after tuning: FP8 single/dual matrix 24 cases with 0
  differing outputs; weight/dtype matrix 120 cases passed; FP4 Golden 128 cases
  with 0 packed or scale mismatches; isolated Torch suite 139 passed; V1 binary
  output comparison 32 cases passed.
- Final performance profiling: run on A5-222; retained two-run means and rejected
  punctures are recorded above.

Not run for this final tuning pass: a fresh TorchAir/GE backend execution, a
separate V1 performance regression, and end-to-end graph performance. CPU checks
are not counted as NPU operator acceptance.

## M0-M6 status

| Milestone | Status |
|---|---|
| M0 | Complete: source/build audit and external handoff handling. |
| M1 | Complete for implemented shapes, groups and UB checks. |
| M2 | Complete: both interfaces and the combined package build. |
| M3 | Frozen V1 evidence complete; pre-change binary comparison not run. |
| M4 | Complete: dual task and shared route 1 pass NPU precision checks. |
| M5 | Eager and Meta/autoFuse checks pass; fresh TorchAir run not run. |
| M6 | Complete for AICore task profiling and retained tuning; graph performance not run. |
