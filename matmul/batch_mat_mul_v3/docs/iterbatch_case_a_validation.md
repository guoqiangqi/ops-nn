# IterBatch Case A: events-k1 migration

## Scope and source

The implementation is ported from `IterBatchAEvents3510` and the Case A
`OutputTile`/`BaseK` planner in the user-supplied
`remote_log/asc/iterbatch_unified_3510_fp16.asc`.
Reference SHA256: `24e27e9f401a040bee92930fd281aaef191e973b2db91e315a30c96d09279536`.

The existing IterBatch strategy and Tensor API tiling key 258 (0x102) are reused.
The 56-byte basic tiling prefix and external Blaze source are unchanged. With
Case C integrated, key 258 uses the operator-local 72-byte IterBatch extension;
Case A uses mode 0. Host and Kernel must be rebuilt together. The ON_THE_FLY
IterBatch branch calls the local Case A implementation when all conditions hold:

- DAV_3510, compact ND inputs/output, no transpose or bias;
- A/B/output all FP16 or all BF16, no mixed types;
- one batch or fewer per launched AIC, iterBatchL1/iterBatchL0=1/1;
- no non-contiguous B view (innerBatch=0), positive dimensions up to 65520;
- one complete aligned A/B input set fits L1; two L0A/B slots and one FP32 L0C
  tile fit the platform capacities.

MIX output, multi-batch-per-core, Basic API, bias and other cases retain their
existing implementations. In particular, N=129 can select the original MIX path;
that case is a fallback regression, not evidence that the local Case A ran.

## Implementation

Host tiling selects the maximum-area output tile, with the standalone planner's
short-side and BaseK tie breaks. BaseK divides aligned K and fits both L0 slots.
Case A validates and caches that plan during eligibility checking, before granting
the single-input-set L1 allowance. Dimensions are checked as 64-bit values before
narrowing; an out-of-range dimension or insufficient L0 capacity rejects this
strategy. Accepted Case A plans bypass the unused legacy tile calculation.
The kernel imports A/B in BaseK slabs into disjoint locations of a full-matrix NZ
L1 layout, prefetches the next slab after consuming the current A/B ready events,
and uses two L0 input slots. Later M/N output tiles reuse retained L1 inputs.
One L0C tile is reused after Fixpipe completes. Tail and no-tail instances preserve
the standalone event ordering and unitFlag=0 behavior.

BF16 is an extension of the supplied FP16 source: scheduling is unchanged and
Fixpipe uses F322BF16. It needs independent device precision/performance checks.
The original Host two-input-slot L1 check now applies only to the unchanged
Basic/MIX/multi-batch paths; the local Case A uses the source's single input set.

## Build and install

```bash
git rev-parse HEAD
bash build.sh --pkg --soc=ascend950 --ops=batch_mat_mul_v3 \
  --vendor_name=caseA --no_force --incremental --ccache=on -j8 \
  > build_case_a.log 2>&1
```

Install the resulting package with the server's existing procedure and confirm
that the caseA vendor is loaded. Building alone does not install it. Both Host
and kernel changed, so updating only the Host library is insufficient.

Run the initial FP16 smoke test:

```bash
ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1 \
bash build.sh --run_example batch_mat_mul_v3 eager cust \
  --example_name=batchmatmul_fp16 --vendor_name=caseA --soc=ascend950 \
  > case_a_fp16.log 2>&1

grep -E 'iterbatch_case_a_v1|FP16 Case A' case_a_fp16.log
```

Expect `kernel_plan=events_k1`, baseM=16, baseN=512, baseK=32 for the example's
B32/M16/K128/N512, and `FP16 Case A PASS`. For B32/M32/K512/N128 expect
baseM=32, baseN=128, baseK=128. These are Host plan diagnostics; confirm the
installed kernel version and runtime function-handle key separately. Key 258
alone cannot distinguish the old Blaze implementation from the new local branch.

## Regression and profiling

```bash
bash build.sh -u --ophost --ops=batch_mat_mul_v3 --soc=ascend950

ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1 \
bash scripts/ci/ops_st_test.sh --soc_version=ascend950 \
  --ops=batch_mat_mul_v3 --test_type=kernel
```

The Case A CSV has 70 cases: 35 FP16-input and 35 BF16-input cases, including
one FP32-output fallback per input dtype. It includes all 14 historical A
shapes, small/uneven batches, aligned and native tails, split M/N output,
L1 capacity boundaries, MIX fallback, original multi-batch controls, and explicit Basic API, transpose,
bias, broadcast, B=33, L1-overflow and FP32-output controls.
The existing `bmmv3_kernel_golden.py` is reused. FP16 uses rtol=0.001 and
BF16 uses rtol=0.008; both set absolute_precision=0.001. The second
precision_tolerances value is ptol (allowed failing-element ratio), set to zero
for every row: all output elements must pass the elementwise tolerance. Preserve other ST results.
The current runner disables memory checking; numerical PASS does not establish
hardware memory safety. Full host UT and kernel ST require CANN and have not run
on the local Windows machine.

Only after correctness passes, run the same sweep with debug logging disabled,
warmup=10/repeat=30, using identical profiler settings. Compare device Task
Duration against both the pre-migration IterBatch and original ASW baselines,
separately for FP16/BF16. No migrated performance gain is assumed.

Return commit SHA, CANN/dependency version, build/install/vendor details,
UT/ST logs, per-shape runtime key and tiling words, profiler command and raw
op_summary through the sibling remote_log directory. Stop for investigation if
compilation, precision, execution completion or routing differs from expectation.

## Local reference comparison

```bash
ITERBATCH_CASE_A_REFERENCE=/path/to/iterbatch_unified_3510_fp16.asc \
python3 -m unittest discover \
  -s matmul/batch_mat_mul_v3/tests/ut/op_host/iterbatch_case_a \
  -p test_iterbatch_case_a.py -v
```

Requires a C++17 host compiler (CXX). The reference comparison additionally needs
the supplied reference; independent boundary tests still run without it. They
cover zero/oversized/64-bit dimensions, minimum L0 capacities (exact and one byte
short), invalid tile sizes/divisors, L1/L0 overflow, batch/core limits, tiny tails
and inactive cores. The test compiles
both planners and both actual kernel class bodies against an API trace model.
It checks identical FP16 call sequences, BF16 scheduling/output conversion,
buffer bounds, consumed events, tails, split MN and inactive cores. It does not
emulate Ascend instruction semantics, asynchronous hardware timing, rounding or
performance, and does not establish successful CANN kernel compilation.


## Direct use with the cloned ops-test-kit

The CSV uses the kernel-mode headers accepted by the cloned ops-test-kit,
including its optional `remark` column for expected path notes. These notes are
not automatic routing assertions: inspect Host/kernel logs separately.

From the ops-test-kit checkout, with the tested caseA vendor environment active:

```bash
python3 -m ttk kernel \
  -i ../ops-nn/matmul/batch_mat_mul_v3/tests/st/arch35/ttk_kernel_batch_mat_mul_v3_iterbatch_case_a_st.csv \
  --plugin ../ops-nn/matmul/batch_mat_mul_v3/tests/assets/bmmv3_kernel_golden.py \
  -d=false -b=release --pc=1 --run=3 --seed=42 \
  --compare=close --task-prof=false -o case_a_regression_result.csv
```

This runs only this CSV against installed release binaries, without invoking
build.sh. The Basic API controls use the source-supported offset_x=128 debug
selector. Transpose, bias, broadcast, B=33, L1-overflow, MIX, and FP32-output
controls must retain their existing paths. Full device numerical validation is
performed by the existing golden. Memory gating remains enabled; it is a Host
memory gate and not an on-device out-of-bounds checker.

For same-tool performance comparisons, keep --pc=1 and --seed=42, switch to
--task-prof=true and --run=30, and use separate result paths for each installed
version. The TTK warmup policy is its own and is not a claim of the earlier
msprof sweep's explicit 10-warmup/30-repeat setup. Repeat each version's run three
times with identical settings. Do not compare across these two collection modes.


## ACLNN Case A only (without a golden plugin)

Use `tests/st/arch35/ttk_aclnn_batch_mat_mul_v3_iterbatch_case_a_st.csv`
for the current Case A validation scope: 42 cases, 21 FP16 and 21 BF16.
These are exactly the kernel CSV rows labelled `historical_case_a` or
`case_a_*`, including the 14 historical shapes per dtype, native tails,
small/uneven batches, split M/N output and the admitted L1 capacity boundary.
All fallback controls are excluded. The kernel CSV remains available separately.

Each row declares only self, mat2 and out, with output_tensor_indexes=(2,),
ND format, contiguous layout and homogeneous input/output dtype. cubeMathType=1
matches the existing FP16 ACLNN example; it is an API math option, not the
kernel-only offset_x Basic API selector. Input ranges and precision tolerances
are preserved from the corresponding kernel rows: FP16 rtol=0.001, BF16
rtol=0.008, atol=0.001 and ptol=0 (no failing elements allowed).

From ops-test-kit, with the installed caseA vendor environment active:

```bash
python3 -m ttk aclnn \
  -i ../ops-nn/matmul/batch_mat_mul_v3/tests/st/arch35/ttk_aclnn_batch_mat_mul_v3_iterbatch_case_a_st.csv \
  --pc=1 --run=3 --seed=42 --golden-mode=Promote \
  --compare=close --task-prof=false -o case_a_aclnn_result.csv
```

No --plugin is needed: the cloned TTK maps aclnnBatchMatMul to torch.bmm.
Promote computes the CPU reference with FP32 inputs for both FP16 and BF16;
PyTorch and the normal TTK runtime dependencies must be installed on the server.
This command uses the installed operator and does not rebuild it. Capture Host
routing logs separately to confirm events_k1 and the loaded vendor/kernel:
ACLNN may transform inputs or select an implementation, so the CSV remark is
an expected route, not an assertion. Key 258 alone does not identify the new
kernel. Disable debug logging when collecting comparable performance numbers.

Local checks cover CSV syntax, tensor shapes, dtype/count parity and conversion
against the source rows. Device execution and numerical accuracy still require
the server's CANN/NPU environment.
