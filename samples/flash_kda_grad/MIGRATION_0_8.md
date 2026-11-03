# FlashKDAGrad: DSL 0.7 to 0.8 migration

The operator now runs on the official DSL 0.8.0 SDK. The migration preserves
its public Python signature, saved-cache/recompute modes, and persistent/staged
schedules. It includes device correctness fixes for resource lifetime, physical
layout, cache reconstruction precision, and per-head synchronization.

## Source and environment

- Destination repository: `anfan/cannbot-dsl_8`, based on `5bcb33e`.
- DSL 0.7 operator/test source: `anfan/cannbot-dsl`, commit
  `ccd56f77d3b965569105588eefa69f1c2f31b485`.
- SDK: official `cannbot-dsl==0.8.0`, CPython 3.12, x86_64 wheel SHA256
  `f9481b882b7290956cee09dfc3014ad1c62bba77c802288271ecfa0cf5359f99`.
- Device validation: CANN 9.3.0, Ascend 950, NPU0, PyTorch 2.13.0 and
  torch_npu 2.13.0.rc1 in a private Conda environment.
- Earlier packages also reported 0.8.0 with different interfaces; verify the
  installed wheel and actual Buffer/RingBuffer API when reproducing results.
- SDK source and the TTK framework were not modified.

## Interface and data-movement adaptation

- Replace `Channel` with `RingBuffer`, `produce/consume` with
  `next_write/next_read`, and channel rewind with `onchip_rewind`.
- Supply explicit `make_layout` objects to Buffer/RingBuffer and reinterpret
  operations. Describe padded NZ storage through `physical_layout`.
- Replace saved copy-engine descriptors and legacy copy keyword arguments with
  `copy_options`, explicit partitions, `permute`, and conversion views. Preserve
  the physical strides of transposed Cube operands.
- Express unsupported dynamic tail padding as zero initialization followed by
  copying the valid rectangle. Clip both source and destination rows of tail
  Fixpipe stores so a short cache cannot overwrite adjacent data.
- Use Torch `transpose` for the host-side TND dbeta tensor view; DSL layout
  operations apply to DSL tensors.
- Import metadata, UT and native TTK assets and register the operator's modules
  in the Native packaging catalog. Catalog registration is not a full wheel
  build verification.

## Resource lifetime and synchronization

- Share sequential L0A/L0B scratch and keep W/U results in disjoint NZ L0C
  panels while they coexist.
- Group disjoint UB temporaries into typed storage views to fit the 32-buffer-ID
  namespace. Reuse scratch only after the preceding phase has retired.
- Preserve synchronization counter lifetimes across Cube/Vector phase joins;
  rewind on-chip allocation at explicit safe joins.
- After the Stage 2 allocation rewind, reserve the live dQg/dR/dW UB slots again
  before allocating Stage 1 scratch. Otherwise scratch can overwrite gradients
  that the persistent path still needs.
- Preserve the full physical NZ panel stride when publishing a slice of a
  stacked L0C result; a logical slice must not acquire a compact physical stride.
- During recomputation, finish previous Vector reads before replacing the plain
  UB A_log/bias buffers, and finish DMA loads before their VF consumers. Skip
  parameter loads for unowned or empty staged tasks. STC 109 exposed this race:
  a head-0 gate prefix matched head-1 bias, making repeated results unstable.

## Recompute precision

The W/U reconstruction retains a third BF16 remainder of the FP32 weighted K/V
operands. All three products accumulate in FP32 before the cache is rounded.
The previous two-component representation lost low bits before that boundary;
STC 014 exposed the resulting dA error. This adds two Cube accumulations per
W/U pair. The cache ABI and output dtypes remain unchanged.

No changes were made to golden arithmetic or native TTK cross_check L2
thresholds. The golden module AST, all 130 STC rows, all 60 exception rows, and
the public `flash_kda_grad_npu` signature were checked against the DSL 0.7 source
commit and remain equivalent.

## Validation status (2026-11-03)

- All 130 STC case IDs have passing results across successive device runs.
  This is cumulative coverage, not one full 130-case run of this final revision.
- The final synchronization fix passed native TTK cross_check L2 on 53 cases:
  all 49 recompute cases plus four saved-cache controls. Existing input/golden
  files were reused with seed `20261027`.
- STC 109 passed all eight outputs. Its dA MERE ratio decreased from 2.20748 to
  1.01290 against the unchanged 1.2 limit. In 80 consecutive calls, head-0 dA
  was bitwise stable and head-1 variation stayed below 2e-10.
- The earlier STC 014 fix passed 19/19 cases and remained passing in the final
  53-case regression. Its earlier dA MERE ratio improved from 1.3073 to 0.9872.
- All 60 exception CSV cases passed 117 existing contract-test instances before
  the final synchronization-only fix. Those contract tests were not rerun after
  this final fix; input validation code did not change.
- The 34 newly prepared input/golden datasets retained identical SHA256 hashes
  for all 680 files. Private replay copies adapted legacy filename suffixes to
  `__shape_...`; the supplied caches and TTK framework were not edited.
- Earlier migration checkpoints passed 120 Host/static checks and selected
  transform/synchronization probes. Those checkpoints alone did not establish
  device precision; the device results above supersede their pending status.
- Full Native packaging, every export variant, and comparative kernel
  performance have not been validated as part of this migration. No device
  performance gain or 0.7/0.8 performance parity is claimed.

## Main checkpoints

| Revision | Main change |
| --- | --- |
| `b4acf17` | Import operator/tests and adapt the DSL APIs |
| `0ba959d` | Share scratch and repair phase lifetime/tail-store handling |
| `49928da` | Protect resident gradients, preserve NZ strides, fix host transpose |
| `5eeb89a` | Retain the third BF16 remainder during recomputation |
| This revision | Prevent per-head parameter buffer races; refresh validation status |

Operator sources remain in `samples/flash_kda_grad`; TTK assets remain in
`test/flash_kda_grad/ttk`. Diagnostic scripts, private source snapshots, and
cached inputs/golden are validation artifacts rather than runtime dependencies.
