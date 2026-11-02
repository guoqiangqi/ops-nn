# FlashKDAGrad DSL 0.8 migration checkpoint

This is an incomplete migration checkpoint. Do not treat it as a validated
operator release: the complete backward kernel does not yet pass the SDK's
cross-core synchronization verification. No migrated STC accuracy case has
passed, and the full STC suite has not been run.

## Source and SDK

- Destination repository: `anfan/cannbot-dsl_8`, base commit `5bcb33e`.
- Operator and test source: `anfan/cannbot-dsl`, commit
  `ccd56f77d3b965569105588eefa69f1c2f31b485`.
- SDK: official PyPI `cannbot-dsl==0.8.0`, CPython 3.12, x86_64 wheel.
- Wheel SHA256:
  `f9481b882b7290956cee09dfc3014ad1c62bba77c802288271ecfa0cf5359f99`.
- Some earlier SDK builds also report 0.8.0 but have different APIs. Check the
  wheel identity and the Buffer/RingBuffer signatures, not just the version.
- Validation environment: CANN 9.3.0, Ascend 950, NPU1, PyTorch/Torch NPU 2.12.
  The SDK was installed into a private directory; the existing environment was
  left unchanged.

## Changes retained

- Import the backward operator, metadata, persistent and staged execution,
  recompute implementation, UT, and native TTK assets.
- Adapt Channel to RingBuffer and the read/write slot API; replace channel
  rewind with on-chip rewind.
- Use explicit Layout objects for Buffer/RingBuffer and reinterpret; express
  transposed operands with permute and the corresponding L0 dimensions.
- Adapt copy options and partitioned Cube/Vector transfers. Express padded NZ
  storage through physical layouts.
- Replace unsupported dynamic tail padding with zero initialization followed
  by a copy of the valid rectangle.
- Pool StageOne row buffers into typed storage views. Pool six DMA-facing
  SingleChunkGateSensitivity buffers into disjoint views of one storage slot
  to satisfy the new buffer-ID allocation limit. Recheck their synchronization
  and memory lifetime during device validation.
- Register the operator in Native packaging and enable the imported white-box
  UT collection. A full Native build has not been validated.

Golden arithmetic and native TTK L2 thresholds must remain unchanged. The golden function AST is identical to the imported implementation; lint and
format directives preserve it during pre-commit. No accuracy fix is claimed.

## Evidence and remaining blocker

- Import and a small NPU1 allocation/computation check passed.
- A selection of 120 Host/static UT checks passed before the latest resource
  pooling changes. This is not an STC accuracy result; rerun after changes.
- Small standalone Cube-to-Vector examples compiled through the full backend,
  including variants with a rewind inside a loop.
- Transform-only examples with several resources, epochs, and conditional
  branches passed. These do not execute the backward operator on the device.
- Full backward compilation currently fails with:

  ```text
  cross-core handoff has no protected access or local rendezvous peer
  ascvec.sync_intra_wait (pipe=6)
  asccube.sync_intra_wait (pipe=11)
  ```

Lowering the cross-core ring depth to one did not resolve the error and was
reverted. Disabling read-sharing optimization also did not resolve it. The
SDK and synchronization verifier have not been patched or disabled.

## Resume on another server

1. Install the matching official SDK into an isolated environment and check
   the imported module path. Use the server's own CANN and Conda setup.
2. Compile the retained standalone synchronization examples, then isolate the
   failing phase of the complete backward kernel. Keep all synchronization
   verification enabled. Do not count transform-only tests as accuracy tests.
3. Rerun Host/static checks, then native TTK cases `kdag_stc_002`,
   `kdag_stc_015`, and `kdag_stc_040`; include both saved-cache and recompute
   paths before starting the full suite.
4. Run all 130 STC cases serially, followed by the 60 exception cases. Use
   seed `20261027`, native cross_check L2, and separate logs/results.
5. Reuse cached inputs/golden only after checking case parameters and reference
   implementation compatibility. The cache is not contained in this commit;
   either transfer it explicitly or regenerate it on the new server.

TTK assets are under `test/flash_kda_grad/ttk`. The CSVs already contain the
recompute attribute. The imported shell scripts are templates with paths and
environment settings from the previous server; review those before use.

Diagnostic logs, scripts, IR, and their SHA256 manifest were backed up locally
as `artifacts/kdag_sdk08_20261102/handoff_diagnostics.tar.gz` in the original
development workspace. They are not required operator runtime files and are
not included in this repository commit. The backup includes failed experiments;
do not rerun transformation scripts against the adapted source blindly.
