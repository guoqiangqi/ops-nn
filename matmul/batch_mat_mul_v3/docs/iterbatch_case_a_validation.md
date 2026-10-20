# IterBatch Case A: admission-only validation

This change admits at most one batch per AIC into the existing IterBatchBasicApi
strategy on DAV_3510. The new admission is restricted to BatchMatMulV3 with
Homogeneous FP16 or BF16 ND inputs/output, no transpose, no bias, and equal batch
dimensions. Mixed A/B/output types and FP32 output are excluded from this extension.
Existing double-buffer capacity checks, tile selection, API selection, tiling
ABI, kernel implementations, and strategy priorities are retained. The original
multi-batch balance check remains enabled for more than one batch per AIC.
For the new case, iterBatchL1 is one, so the capacity-based grouping balance
estimate is skipped. This does not add the standalone ASC events-k1 pipeline.

## Build and install on the server

Record the checked-out commit and build the operator using the existing toolchain:

```bash
git rev-parse HEAD
bash build.sh --pkg --soc=ascend950 --ops=batch_mat_mul_v3 --vendor_name=baseline_nn -j8
```

Install the generated package with the server's existing installation procedure.
Confirm the logs load the newly installed vendor's host library and kernels.
Building the package alone does not update the installed operator. Keep the
Ascend/CANN version, device, and ops-tensor dependency version unchanged.

## Host UT

```bash
bash build.sh -u --ophost --ops=batch_mat_mul_v3 --soc=ascend950
```

The added BatchMatMulV3IterBatchCaseATest fixture checks the historical 14 A
shapes, few-batch tails, exact/insufficient double-buffer capacity, rejection of
unsupported single-batch inputs, and representative original multi-batch rules.
Run the existing tiling tests as well to catch changes in expected routing.
These CANN-dependent tests have not been compiled or run on the local Windows host.

## Device correctness and routing

Run the existing and new kernel ST CSVs (19 new cases: 14 historical A shapes,
three few-batch/tail cases, and two multi-batch controls):

```bash
ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1 \
bash scripts/ci/ops_st_test.sh \
  --soc_version=ascend950 \
  --ops=batch_mat_mul_v3 \
  --test_type=kernel
```

The new CSV is tests/st/arch35/ttk_kernel_batch_mat_mul_v3_iterbatch_case_a_st.csv.
The existing bmmv3_kernel_golden.py and its numerical tolerances are reused.
The runner currently disables memory checking; correctness PASS is not evidence
of memory-safety checking. Preserve the original ST results as regression evidence.

For the historical 14 A shapes, expect the runtime function-handle key to change
from 2 (0x2, ordinary batch Tensor API) to 258 (0x102, IterBatch Tensor API),
and expect iterBatchL1/iterBatchL0 = 1/1. Check actual routing rather than relying
on testcase names or an IsCapable entry message. The N=129 tail cases may select
the existing MIX/Fixpipe output path and therefore do not necessarily use 0x102.
The few-batch cases must complete even when launched with inactive AICs.

## Performance comparison and returned files

Reuse the existing aclnn sweep harness, inputs, warmup=10 and repeat=30 against
the installed package. Save host tiling logs separately from performance runs;
debug logging must not be used to judge steady-state latency. Compare device
Task Duration, not host launch-plus-sync time. No speedup is assumed at this step.

Return results through the sibling remote_log directory, with:

- commit SHA, build/install commands, selected vendor/library path and CANN version;
- host UT log and the new ST run/result files under st/log/batch_mat_mul_v3;
- per-shape runtime key and tiling words;
- profile command, raw op_summary, and summarized durations for the same baseline shapes.

Stop after this admission-only commit. If precision fails, execution hangs, or
routing differs, investigate that result before adding K segmentation or changing
L1 slots. No on-device correctness or performance claim is made by the local checks.

## Standalone FP16 ACLNN example

`examples/arch35/test_aclnn_batchmatmul_fp16.cpp` follows the existing arch35
BatchMatMul example. It runs B=32, M=16, K=128, N=512 with all three tensors
explicitly declared ACL_FLOAT16, contiguous ND, no transpose and no bias.
It checks every output against a CPU reference and exits nonzero on mismatch.
The deterministic binary fractions make this a correctness and routing smoke
test; it does not report performance.

After installing the modified baseline_nn operator package, run from the repo root:

```bash
ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1 \
bash build.sh --run_example batch_mat_mul_v3 eager cust \
  --example_name=batchmatmul_fp16 --vendor_name=baseline_nn --soc=ascend950 \
  > case_a_fp16.log 2>&1

grep -E 'iterbatch_case_a_v1|FP16 Case A' case_a_fp16.log
```

Expect probe types(A,B,C)=(1,1,1), an accept marker, and FP16 Case A PASS.
Verify the final runtime tiling key separately (expected 0x102); PASS alone
only establishes numerical correctness, not strategy selection.


## BF16 admission

The same single-batch-per-core path now accepts A/B/output all BF16, in addition
to all FP16. Both use two bytes per element, so the existing alignment, L1/L0
capacity calculations and tiling layout are unchanged. No kernel or strategy
has been added. A/B/output mixed types, including BF16 inputs with FP32 output,
remain excluded from the single-batch extension.

Use the existing BF16 sweep on the server with B=32, M=16, K=128, N=512 first.
Expect types(A,B,C)=(27,27,27), accept and (for the unchanged Tensor API settings)
key 0x102. The standalone batchmatmul_fp16 example remains FP16.
Check BF16 numerical correctness against a reference built from the actual
BF16-rounded inputs; choose tolerances for BF16 output, not the FP16 example's
tolerance. Then compare performance against the original BF16 path on the same
server and profiler settings. FP16 timings do not establish a BF16 speedup.
