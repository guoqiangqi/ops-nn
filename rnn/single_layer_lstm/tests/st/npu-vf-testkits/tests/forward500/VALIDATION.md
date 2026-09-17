# ACLNN forward validation — 2026-09-17

This is the historical **a5-v2 artifact's forward500** record. The later public
backward wiring and explicit H=0 rejection use new host binaries; see
[current wiring validation](../ACLNN_WIRING_VALIDATION.md). Do not transfer the
old 488 precision PASS receipts to the new binary identity or replace the six
old H=0 NOT_SCORED rows with numerical PASS.

This is the MR #10108 / v1 candidate, rebased onto upstream
`668c648ae1aa1657d0a2cff7b289cb6e0ceef59d`. The tested source was base
`249ee030e62c38d1e7dd4764f5b341a6833d8701` plus the production ACLNN/L0/host and
default ST bridge changes committed with this document. The artifact directory
suffix `a5-v2` is a build revision, **not** branch `feat/single-layer-lstm-a5rnn-v2`.

## Scope and current score

- All 500 NPU rows produced outputs through the default ACLNN route.
- Verified strict three-way score: **488 PASS, 0 numerical FAIL, 12 NOT_SCORED**.
- Rows 102–107 have computed outputs but remain unscored. The 2026-09-17 resume
  revalidated/reused case102 chunks 0–3, then stopped after chunk4's three uploads
  failed with `lost connection`. Separate SSH checks also failed intermittently.
  No new numerical verdict resulted. Complete files and failed partials are retained.
- Rows 311–316 have H=0. The selected CUDA reference returns `CUDNN_STATUS_BAD_PARAM`.
  Their NPU/CPU empty-shape contracts agree, but they remain NOT_SCORED, not PASS.
- `train=True` means training-mode forward only. No backward or performance validation.
- Host UT: 30/30 (5 budget, 20 tiling, 5 infer). Source hashes still match the tested files.
- CPU harness contract tests: 44/44, rerun on 2026-09-17. These are not precision cases.

The six memory-admission refusals at rows 87–92 occurred before device execution.
They were separately completed using whole-tensor CPU FP64 RNG draws followed by
per-tensor declared-dtype transfer. All original input fingerprints were checked;
there was no chunked RNG, new seed, dtype change, or hidden backend retry. Original
refusal receipts and the explicit replacement selection are retained.

## Tested chain and identities

```text
Python npu_vf_testkits.lstm
  -> torch.ops.npu_vf_testkits.lstm (PrivateUse1 C++ extension)
  -> candidate aclnnLSTMGetWorkspaceSize / aclnnLSTM
  -> production Ascend950 composition / l0op::SingleLayerLstm
  -> framework infer / tiling / packaged SingleLayerLstm kernel
```

The bridge does not pad, cast inputs, add biases, compose layers, or synthesize
empty outputs. Those behaviors belong to the production ACLNN implementation.
The default extension contains no raw kernel launcher or L0 implementation object.
This validates ACLNN and below, not installed op-plugin's `aten::lstm` dispatch.
It requires an explicitly selected candidate DSO and OPP; stock CANN is not a fallback.

| Artifact | SHA256 |
| --- | --- |
| `_C.abi3.so` | `fe22dab27fa610ab64bfe008a924241af2af858ce06452c74b6b74fcba57258a` |
| `libcandidate_lstm_api.so` | `6f6d1bd1a7c9ad7ae0e46c99cbfd4611e30b611d07ac6a73e97768ffec76787a` |
| Complete OPP vendor manifest | `5d95a7992f489df37a44425a6e5a13fad2736bac071c57b9b9ebe74508f45070` |

All 59 public-API build source/header hashes were rechecked against this source
on 2026-09-17 with zero mismatches. File manifests and process library maps are
not equivalent to a per-kernel dispatch trace; no stronger tracing claim is made.

## Environments and scoring contract

| Leg | Qualified environment |
| --- | --- |
| NPU | a5r / xc-lane1, card 0, Ascend950PR, CANN 9.1.0; Python 3.13.14, torch 2.12.0+cpu, torch_npu 2.12.0, NumPy 2.5.1 |
| GPU | gpu-20101, A100 GPU0, Python 3.12.3, torch 2.12.1+cu132; CUDA runtime 13.2.75, cuDNN 9.20.0.48, cuBLAS 13.4.0.1, Triton 3.7.1, NumPy 2.1.3 |
| Golden | Same Linux torch 2.12.1+cu132 environment, CPU FP64 on already declared-dtype-snapped inputs |

GPU uses default CUDA `torch._VF.lstm` dispatch at the declared FP32/FP16/BF16
dtype. Both cuDNN and matmul TF32 are allowed; autocast is disabled and default
intermediate/reduction settings are retained. No backend is substituted on error.
All three ordered input fingerprints and attributes must match before scoring.

The unchanged cross-check L2 judge scores `y`, `h_n`, and `c_n`. MARE/MERE/RMSE
result fields are **NPU-error / GPU-error ratios relative to CPU FP64**, not raw
absolute errors. Special values are compared position by position. Missing or
errored references remain in the 500-row denominator.

## Evidence locations

The companion workspace report is `skills-dev/reports/rebase-full500-20260916/`:
source manifests, original run receipts, host UT logs, H=0 audit, transport events,
and unchanged scorer sources are retained there. Large tensors are not committed.

Remote artifacts are under:

- NPU: `/home/xc/vflstm-lane1/l0op-mr10108-20260916/`.
- GPU: `/home/test/v1-spot4-20260916-codex/rebase-full500-20260916/`.

These paths are evidence locations, not prerequisites for the self-contained
runner and CPU contract tests in this directory.
