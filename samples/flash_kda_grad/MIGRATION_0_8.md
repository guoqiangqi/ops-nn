# FlashKDAGrad DSL 0.8 migration checkpoint

This remains a work-in-progress checkpoint, not a validated operator release.
The latest candidate passes one complete persistent full-and-tail transform
and 120 Host/static checks. It has not been executed on an NPU. Earlier
intermediate candidates passed four standalone accuracy checks; those results
must not be attributed to the final source or to the 130-case STC suite.

## Source and environment

- Destination: `anfan/cannbot-dsl_8`, following checkpoint `b4acf17`.
- Imported operator/tests: `anfan/cannbot-dsl`, commit
  `ccd56f77d3b965569105588eefa69f1c2f31b485`.
- Official `cannbot-dsl==0.8.0`, CPython 3.12, x86_64 wheel SHA256:
  `f9481b882b7290956cee09dfc3014ad1c62bba77c802288271ecfa0cf5359f99`.
- Validation environment: CANN 9.3.0, Ascend 950, PyTorch/Torch NPU 2.12.
  Earlier builds also called 0.8.0 have different interfaces; check the actual
  Buffer/RingBuffer API and wheel identity.
- No SDK or TTK framework changes are included in this migration.

## Changes since the preceding checkpoint

- Preserve synchronization counter lifetimes at Cube/Vector phase boundaries,
  while rewinding resources at explicit retired-phase joins.
- Share sequential L0A/L0B storage across contractions. Keep two disjoint NZ
  L0C panels because W and U coexist during reconstruction.
- Group disjoint typed UB temporaries to fit the 32-buffer-ID namespace.
  Full and masked Stage 1 branches use a common scratch declaration after
  Stage 2; reserve only the capacity required by resident gradient storage.
- Retain the existing per-branch arithmetic and add a common Stage 2 retirement
  handoff before declaring shared Stage 1 resources.
- Omit the softplus-only sensitivity epilogue from full-chunk specializations:
  public dispatch enables full chunks only for a bounded gate. Softplus uses
  the masked specialization and retains its epilogue.
- Clip the source as well as the destination of the three reconstruction
  L0C-to-GM tail stores. Without the source clip, the generated Fixpipe could
  store 64 rows into a shorter cache and overwrite neighboring caches.

Golden arithmetic, CSV cases and acceptance thresholds are unchanged. The
golden module AST still matches the imported implementation. This checkpoint
does not claim a performance improvement.

## Validation evidence and limits (2026-11-03)

- Latest source: 120 Host/static tests passed, 1026 deselected.
- Latest source: complete persistent transform and synchronization verification
  passed for `(beta_fp32, full, masked, gate_fp32, staged, beta_grad_fp32,
  cube_causal) = (True, True, True, False, False, False, True)`.
  Transform-only success does not establish device execution or precision.
- Intermediate source: saved-cache BNSD lengths 1, 16 and 64, plus recompute
  length 16, passed all eight output checks against CPU staged and FP64 autograd
  references using the existing UT precision helper. Rerun after this checkpoint.
- A standalone NPU microtest verified that two simultaneously retained L0C
  results occupy disjoint storage. This is not a complete-operator test.
- Three native TTK attempts (`002`, `015`, `040`) reached input loading but
  failed at NPU initialization with `507033 / TsdOpen failed`. An independent
  allocation/arithmetic preflight also failed. No STC precision PASS is claimed.
- The current server exposes only NPU0. No device reset or driver change was
  attempted. Native packaging, all export variants, full STC precision and
  performance remain unvalidated.

## Resume on the next server

1. Activate that server's CANN/Conda environment and verify SDK identity. Check
   a real NPU allocation and arithmetic operation before starting the suite.
2. Rerun small saved-cache and recompute cases, including persistent full,
   tail and mixed chunks, softplus, BNSD/BSND and variable-length TND.
3. Rerun the existing frontend/lowering checks for representative saved and
   recompute variants. Only the specialization listed above is confirmed for
   this latest source.
4. Run native TTK `002`, `015`, `040`, then all 130 STC cases serially with
   seed `20261027` and the unchanged native cross_check L2 preset.
5. Reuse the user-provided cache only after checking inputs, shape and dtype.
   It contains 96 original cases, excluding the replaced `022/065/066/067`,
   and no `101..130` recompute cases. Generate missing data in a new directory.
   Never substitute the former oversized definitions for the four replacements.
6. The available TTK snapshot requires regular case directories and the bin
   golden suffix `__shape_...`; the supplied cache uses `_shape_...`.
   Make private copies with compatible filenames and verify identical payload
   hashes. Do not rename or overwrite the supplied cache or patch the framework.
7. Run the 60 exception cases after device correctness is established. Run local
   pre-commit before a subsequent push; commit/push from the local checkout.

Operator and TTK assets remain under `samples/flash_kda_grad` and
`test/flash_kda_grad/ttk`. Diagnostic scripts, IR, CPU reference caches and
temporary TTK copies are outside the repository and are not runtime dependencies.
