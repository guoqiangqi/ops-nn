# IterBatch Case C: resident/stream implementation

## Scope and dispatch

Host and Kernel are ported from the strict Case C path in the supplied
`iterbatch_unified_3510_fp16.asc` (`MakeResident(..., true, ...)` and
`IterBatchStream3510`). Reference SHA256:
`24e27e9f401a040bee92930fd281aaef191e973b2db91e315a30c96d09279536`.

Case C is an internal fallback of the existing `ITER_BATCH_BASICAPI` strategy.
The existing full-input planner runs first, preserving Case A and multi-batch
selection. There is no separate Case C strategy or batch-model value.

NN Tensor API ON_THE_FLY IterBatch reuses key **258 (0x102)** with the operator-local
**72-byte** `BatchMatMulV3IterBatchTilingData`: the unchanged 56-byte basic prefix
followed by `mode`, `kL1`, `streamPanel`, and `residentPrefetch`. Mode 0 retains the
existing full-input Kernel dispatch (including Case A); modes 1..4 select Case C.
Every producer of key 258 emits the complete extension, including mode 0.
Transposed, Basic API, MIX and other operators retain their old layouts.
Kernel initialization derives buffer shapes/slots and tails from this compact
wire data and uses the actual launched block count. The expanded Case C parameter
object is internal, not a second serialized ABI.

Eligibility requires compact ND A/B/output, equal batch axes and totals,
no transpose or bias, Tensor API enabled, and homogeneous FP16 or BF16.
Fused nodes, mixed types, FP32 output, broadcast, and non-contiguous transpose
views are excluded. Zero dimensions, dimensions above 65520, invalid batch/core
counts and insufficient memory reject the candidate. A failed probe clears its
cached plan. Other strategies handle rejected candidates.

The planner takes platform capacities explicitly and checks dimensions before
32-bit conversion. It retains the reference candidate ordering and tie breaks:
resident prefetch, input copy count, output tile area, BaseK, then L1 K span.
The strict per-batch L1 budget reserves two resident slots whenever a core may
own multiple batches. Two L0A/B slots and two FP32 L0C slots are used.

Modes are 1=A_K, 2=B_K, 3=A_PANEL, 4=B_PANEL. A/B residency is symmetric; K-stream
modes retain the complete resident output dimension, while full-K panel modes
can split both M and N. Physical local layouts are 16-aligned; compact GM
shapes retain their native tails. Each core owns the contiguous interval
`[batch * core / blocks, batch * (core + 1) / blocks)` using 64-bit products.
Next-batch prefetch follows that interval. Queue order, the small-tile Cube
barrier, MMAD unitFlag 2/3, Fixpipe unitFlag 3 and final PIPE_ALL match the ASC.
Case C keeps inputs in L2, matching the reference auto policy.

BF16 uses identical scheduling and F322BF16 output conversion. Both dtypes
still require independent remote precision and performance validation.

## Local validation

From the ops-nn root, with a C++17 compiler (`CXX` if not on PATH):

```bash
ITERBATCH_CASE_C_REFERENCE=/path/to/iterbatch_unified_3510_fp16.asc \
python3 -m unittest discover \
  -s matmul/batch_mat_mul_v3/tests/ut/op_host/iterbatch_case_c \
  -p test_iterbatch_case_c.py -v
```

The seven local tests cover:

- 4,536 reference planner comparisons, 2,403 admitted plans, all four modes;
- dimension limits, wide-input rejection, minimum/asymmetric L0 capacities,
  exact and one-byte-short L1 budgets, input coverage and batch balance;
- actual Host class/method bodies compiled against framework stubs: eligibility,
  serialization, key, block count and stale-plan rejection;
- 64 kernel model cases and 64 ASC/port call-trace comparisons, each exercising
  FP16/BF16, all modes with/without tails, small/uneven batches and inactive cores;
- per-slot bounds, queue allocation/dequeue/free lifetime, exact output coverage,
  and independent integer matrix multiplication through modeled ND2NZ/LoadData
  indexing for every mode both with and without tails;
- unchanged strategy order, exact/non-overlapping template key coverage, compact parameter decoding,
  legacy ABI preservation, and CSV shape/dtype parity.

The reference comparisons alone skip when the external ASC is unavailable;
independent Host, planner, kernel model and CSV checks still run. The model is
synchronous and does not emulate device instruction semantics, asynchronous
hazards, FP16/BF16 quantization or performance. Passing it does not establish
CANN compilation, device numerical accuracy or hardware memory safety.

Case A's separate boundary and 11,592 reference trace regressions also pass.
All Case C test files are local to this operator. Standard SDK Host tests are in
`tests/ut/op_host/test_batch_mat_mul_v3_iterbatch_case_c_tiling.cpp` and are
picked up by the existing `test_*_tiling.cpp` discovery.

## Remote build and Host UT

Run from ops-nn on the configured CANN/DAV_3510 server:

```bash
git rev-parse HEAD
bash build.sh -u --ophost --ops=batch_mat_mul_v3 --soc=ascend950
bash build.sh --pkg --soc=ascend950 --ops=batch_mat_mul_v3 \
  --vendor_name=caseC --no_force --incremental --ccache=on -j8 \
  > build_case_c.log 2>&1
```

Install the resulting package using the server's existing procedure and activate
its vendor environment. Building is not installation. Both Host and Kernel must
be updated together because key 258 now uses the extended ABI (old Host/Kernel binaries cannot be mixed). Confirm the loaded vendor,
commit, CANN version and runtime function key before interpreting device results.

## Remote regression

There are 52 kernel cases: 34 Case C cases (17 shapes per dtype) plus 18 controls.
The controls cover Basic API, transpose A/B, bias, broadcast, FP32 output, no
resident fit, existing Case A and existing multi-batch full-input routes.
The ACLNN CSV contains only the same 34 Case C cases.

From the sibling ops-test-kit checkout, with the installed vendor active:

```bash
ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1 \
python3 -m ttk kernel \
  -i ../ops-nn/matmul/batch_mat_mul_v3/tests/st/arch35/ttk_kernel_batch_mat_mul_v3_iterbatch_case_c_st.csv \
  --plugin ../ops-nn/matmul/batch_mat_mul_v3/tests/assets/bmmv3_kernel_golden.py \
  -d=false -b=release --pc=1 --run=3 --seed=42 \
  --compare=close --task-prof=false -o case_c_kernel_result.csv \
  > case_c_kernel.log 2>&1

ASCEND_GLOBAL_LOG_LEVEL=0 ASCEND_SLOG_PRINT_TO_STDOUT=1 \
python3 -m ttk aclnn \
  -i ../ops-nn/matmul/batch_mat_mul_v3/tests/st/arch35/ttk_aclnn_batch_mat_mul_v3_iterbatch_case_c_st.csv \
  --pc=1 --run=3 --seed=42 --golden-mode=Promote \
  --compare=close --task-prof=false -o case_c_aclnn_result.csv \
  > case_c_aclnn.log 2>&1
```

The ACLNN runner uses its built-in torch.bmm mapping; Promote computes the CPU
reference with FP32 inputs for both FP16/BF16. FP16 rtol=0.001, BF16 rtol=0.008,
atol=0.001, ptol=0: every element must pass. No custom ACLNN golden plugin is needed.
The commands use installed binaries and do not rebuild the operator.

Check `[iterbatch_case_c_v1] kernel_plan=resident_stream`, key 258, nonzero mode and the tiling
words. Remarks describe expected routes; the CSV runner does not enforce routing.
ACLNN may transform inputs or choose another implementation, so retain its Host
routing logs separately. The four aligned B=7 mode probes are:

| M | K | N | Expected mode |
|---|---|---|---|
| 64 | 256 | 1024 | 1 (A_K) |
| 256 | 1024 | 64 | 2 (B_K) |
| 128 | 256 | 1024 | 3 (A_PANEL) |
| 512 | 512 | 256 | 4 (B_PANEL) |

Re-run the existing Case A kernel CSV as a routing/numerical regression. Stop and
investigate any compilation, precision, completion or route mismatch. After
correctness passes, disable debug logging and compare profiling with the previous
installed version using identical runner settings and separate output files.
No performance improvement is assumed from the source port.

**Remote validation pending:** the local Windows host has no CANN/NPU environment.
The full SDK Host UT, kernel compilation, installation and device runs above must
be performed remotely. Preserve their logs with the tested commit SHA.
