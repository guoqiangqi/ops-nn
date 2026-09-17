# Public ACLNN wiring and H=0 rejection — 2026-09-17

Candidate: c19b855ec9178c1c3736c88e5eb665fab3fb8d02 plus the committed
testkit layout/autograd and production H=0-rejection changes containing this file.
WIP: **this is not full forward500 or backward precision qualification**.

## Actual routes

- Forward: Python → torch.ops extension → explicitly selected aclnnLSTM →
  production L0/framework/packaged kernel.
- Autograd: retain the seven actual public forward saved-output lists, then
  call explicitly selected aclnnLstmBackward. No random saved states, raw
  backward launcher, test-side padding, dtype widening, or fallback.
- Backward rank-3 base-storage descriptors follow upstream op-plugin's NCL
  convention; bytes, dtype, strides and storage offset are preserved.
- Both public symbol pairs are resolved with dlopen/dlsym and checked by dladdr.
- Missing upstream gradients are zero seeds; a missing autograd graph is an
  error, not an excuse to manufacture zero result gradients.

## Bounded device validation

a5r / xc-lane1 / card0 only; Ascend950PR, CANN9.1.0,
Torch2.12.0+cpu / torch_npu2.12.0 / Python3.13.14.

| Checks | Result | Meaning |
| --- | --- | --- |
| FP32/FP16/BF16 forward, T3 B2 I8 H8 L1 | 3 computation smoke PASS | CPU FP64 comparison, not GPU-relative score |
| FP32 backward L1/L2 × time-first/batch-first | 4 computation smoke PASS | All inputs, initial-state and parameter gradients computed |
| FP32 backward seeded by y only / hn only / cn only | 3 computation smoke PASS | Unused outputs' seeds correctly zeroed |
| H=0, T3 B5 I33, three dtypes × two layouts | 6 expected rejections | Public forward prepare returns 161002; no empty success |
| FP16/BF16 backward | 2 expected rejections | 561103 dtype/format mismatch / 161002 unsupported dtype; NOT supported-gradient PASS |
| double backward | 1 expected rejection | Explicitly unsupported, not silently detached |

The initial 19 checks consist of **10 computation smokes + 9 rejection checks**.
An additional FP32 L1 `lstm_train` Python-wrapper check passed through public
forward/backward after removing the fabricated-zero-gradient fallback: all
seven gradients compared against CPU FP64 with the same dtype-snapped seeds,
maximum gradient absolute error 1.0433619418437345e-7 (`wrapper-v1.json`).
Total: **11 computation smokes + 9 expected-rejection checks**, not 20 precision
cases or a new full-corpus score.
FP32 comparison tolerance: rtol1e-4/atol2e-6; maximum absolute error across the
four L1/L2 forward-and-gradient checks is 1.3478002203193284e-7. FP16/BF16
forward use coarse smoke tolerances (see worker); none of these are the L2
three-way precision judge or a performance benchmark.

Default build still compiles exactly three host TUs (extension init, registration,
public adapter); no diagnostic TU or -xasc compilation. Initial configure failed
because Torch_DIR was absent; explicit existing-venv Torch and torch_npu paths
fixed it. Initial failure log is retained. No kernel rebuild was required.

CPU checks rerun: forward500 harness44/44; source layout/autograd isolation10/10;
missing-graph no-fallback1/1 (empty and nonempty subcases). These are not device
precision cases. The prior host UT30/30 is historical, not rerun here.

## Immutable artifact identities

- New extension SHA256:
  `4ad5ce50a8c3d566c6886514edae60e8bad4f9f29c7ba16664d23c37139f78f9`.
- New forward public DSO (H=0 rejection) SHA256:
  `89db26656b53160f1a06e1ef5d116b288e5287ade796a2781d65839c2aaab0ab`.
- Unchanged c19 public backward DSO SHA256:
  `9db99f5e33e182a4b5f0271d12c18fdccc328d1347e420841b8d3329d549a2be`.
- Existing forward OPP manifest SHA256:
  `5d95a7992f489df37a44425a6e5a13fad2736bac071c57b9b9ebe74508f45070`.
- Existing Grad OPP manifest SHA256:
  `2f0d8c3b69f78657d218daad83c57e60ea3d9309eca670feb7b63cc1f57b9a58`.

Remote evidence root:
`/home/xc/vflstm-lane1/l0op-mr10108-20260916/aclnn-wiring-20260917`.
Includes source manifest, compiler commands, binary hashes and per-process
`smoke-v1/*.json` / logs. These traces identify selected public entry DSOs;
this run did not collect a new per-kernel NPU profiler trace.

## H=0 and forward500 accounting

The user selected explicit rejection for the six CUDA H=0 BAD_PARAM scenarios.
Production Ascend950 forward now rejects H=0 before the B=0 empty-result branch;
B=0/H>0 and I=0 contracts are unchanged. Do not change the pinned corpus/judge
or retrospectively turn old empty-result receipts into rejection successes.

Live GPU-host inspection still finds **488 old-candidate precision PASS,
zero numerical FAIL**. Cases102–107 have no completed score; cases311–316 are
old-candidate NOT_SCORED due to the reference errors. New H=0 rejection checks
are separate contract evidence, not six new numerical PASS results.

## Remaining limitations

FP16/BF16 public backward contracts remain unfixed; non-aligned backward sizes,
full backward corpus, hard-case three-way gradients and performance are not
qualified by this smoke. Production forward still retains internal FP32 states;
no cache-quantization optimization is included. The public saved states obey
the current public dtype contract, which is one reason the narrow backward
interface still needs a coordinated production fix.
