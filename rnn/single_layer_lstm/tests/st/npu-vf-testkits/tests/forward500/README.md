# Forward500: self-contained strict forward harness

Only the pinned 500-row name-seeded forward corpus is used. No backward or performance benchmark is run.
This directory contains every data/source dependency needed by its runners and CPU contract tests;
no workstation reports directory or installed TTK package is required.

## Evidence and route boundaries

The default acceptance route is Python -> torch.ops.npu_vf_testkits.lstm ->
aclnnLSTMGetWorkspaceSize/aclnnLSTM -> host l0op::SingleLayerLstm -> packaged kernel.
The build defaults to ACLNN. The runner still requires an explicit --backend aclnn to prevent an older
diagnostic extension from being accepted merely because it imports successfully.

The NPU runner requires --backend with one of l0op, aclnn, or raw_diagnostic.
The loaded extension must expose exactly that value as npu_vf_testkits._C.forward_backend,
and its actual library path/hash must match the requested candidate. Missing/mismatching metadata is an error,
not a reason to retry another backend. The same requested/observed route is recorded in every row receipt.

- aclnn: the default public-API acceptance route; successful initialization is not proof of full-corpus correctness.
- l0op: explicit diagnostic host calls to the internal operator, not public ACLNN adapter coverage.
- raw_diagnostic: historical direct-kernel isolation, not host l0op or public ACLNN validation.

The scorer also requires --backend; missing/mixed-route receipts are NOT_SCORED and remain in the denominator.
No raw result can silently become host/public-API acceptance. Use a fresh output directory for each built route.

For --backend aclnn, extension identity alone is insufficient. The runner additionally requires
--aclnn-library-sha256, --opp-manifest and --opp-manifest-sha256. NPU_VF_ACLNN_LIBRARY must name
one absolute existing entry-library file with that SHA. ASCEND_CUSTOM_OPP_PATH must name one explicit
absolute vendor directory, not a colon-separated search list. Both requested and resolved paths are recorded.

The OPP manifest is outside the vendor directory, with schema1 and a files object mapping canonical relative
POSIX paths to SHA256. It must cover the complete vendor regular-file set. Every file hash is checked; missing,
extra or changed files, absolute/traversal paths, duplicate JSON keys and escaping symlinks are rejected.
Only internal regular-file symlinks are supported, not directory symlinks. This schema is shared with the OPP builder.
Manifest keys remain exactly schema/files. Internal symlink contents are pinned like regular files; observed
link targets are recorded separately in the receipt and must resolve inside the vendor root.
The receipt binds extension SHA, ACLNN entry SHA and OPP manifest SHA; ACLNN scoring explicitly requires all three.
This is static identity validation, not proof of actual dynamic loading: collect the real entry/library/kernel
loading trace separately. The harness never relabels a static manifest as observed loaded-kernel evidence.

## Immutable numeric contract

| File | SHA256 |
| --- | --- |
| forward.csv | 3ba61269643e095a99a6a7e8dfb7a601d365d59ad0a7d3413da1e0f905aaa572 |
| legs_common.py | d47d7b147bc7ece1150886df591cd7f3c83ba9cfbd1b542956276e4cb5625d3c |
| judge/cross_check.py | 2d60ae4a1fef720adcca63db24124a7301e5dee3f373c505b67d60c2f6e8ba6b |
| judge/resolve.py | f9d9ab566b7afcb87cb523bdcc39294da4976f3272353b207f47cf19dfc0399c |
| runtime_checks.py | 448c515a651b64792cf93effe5055f2a912571d9fbe5263c2c62f2943059ab44 |

The builder is retained byte-for-byte. Its historical header, import paths and retry-capable run_leg are not used:
reference_forward500.load_builder selects only pinned input-generation definitions through an AST allowlist.
Do not import or execute legs_common.py directly. Both reference legs call torch._VF.lstm directly without retries.
Likewise only the numerical definitions of the byte-pinned judge are loaded, not its TTK imports. The judge formula,
L2 thresholds and dtype small-value rules are unchanged. runtime_checks.py is an immutable imported helper;
its older four-input standalone CLI is not the entry point for this corpus.

Inputs are deterministically name-seeded, in the original draw order, snapped to the declared dtype.
CPU golden widens those already-snapped values to FP64, never the old FP16-to-FP32 promotion.
CUDA/NPU use the declared FP32/FP16/BF16 dtype. Ordered raw-byte fingerprints must match across all three legs.
train=true is forwarded unchanged; no gradient call occurs and GradMode is not replaced with inference/no_grad.

The CPU/GPU chain remains strictly Linux/Python3.12/NumPy2.1.3/official Torch2.12.1+cu132,
CUDA13.2, A100 CC8.0. Both TF32 permissions are true, autocast is disabled, reduction defaults are unchanged.
TF32 override variables must be unset. Actual dispatch/API/kernel trace and loaded-library isolation are required;
numeric libraries must resolve under the selected environment, with only the observed libcuda driver exception.
There is no fallback to an unqualified wheel or library tree.

NPU versions/device visibility come from an explicit SHA-pinned environment profile, not a deployment path.
The supplied profile preserves the prior exact Torch2.12.0+cpu/torch_npu2.12.0/card0 contract;
Python/NumPy are recorded as before. Another authorized chain requires a reviewed different profile.
Profiles do not install software or authorize a device by themselves.

## Run from this directory

Use prepared uv environments; these commands do not upload data. Set shell variables to reviewed environment
interpreters, source/library identity and fresh artifact directories. CPU_TEST_PYTHON needs NumPy and torch
for input-only tests, but no CUDA/NPU runtime. REF_PYTHON and NPU_PYTHON must meet the strict runtime contracts.

CPU-only harness tests (no VF LSTM/device execution; temporary scoring fixtures are synthetic):

    uv run --no-project --python "$CPU_TEST_PYTHON" -m unittest -v \
      test_reference_forward500 test_score_full500 test_backend_contract test_aclnn_identity test_vendor_access

CPU FP64 plus default-CUDA references, serial with stop on first error:

    uv run --no-project --python "$REF_PYTHON" reference_forward500.py \
      --out "$REFERENCE_OUT" --start 0 --end 500

NPU default ACLNN example. The environment paths below must be absolute and select the reviewed entry library
and single installed vendor. Start with a fresh-process bounded smoke; the example runs only idx0.
Do not expand to --start 0 --end 500 until current execution blockers are resolved and the run is explicitly resumed.

    NPU_VF_ACLNN_LIBRARY="$ACLNN_LIBRARY" ASCEND_CUSTOM_OPP_PATH="$OPP_VENDOR" \
    ASCEND_RT_VISIBLE_DEVICES=0 uv run --no-project --python "$NPU_PYTHON" run_npu_full500.py \
      --backend aclnn --testkit ../.. --library-sha256 "$LIBRARY_SHA256" \
      --aclnn-library-sha256 "$ACLNN_LIBRARY_SHA256" \
      --opp-manifest "$OPP_MANIFEST" --opp-manifest-sha256 "$OPP_MANIFEST_SHA256" \
      --source-commit "$SOURCE_COMMIT" --environment-profile profiles/npu-environment.json \
      --environment-profile-sha256 663e2d4c8023ffb2bfc7ad5eac23986c590833d69a99519b3e09e774671350c5 \
      --capture-vendor-access --out "$NPU_OUT" --start 0 --end 1

Three-party scoring for the default ACLNN route:

    uv run --no-project --python "$CPU_TEST_PYTHON" score_full500.py --backend aclnn \
      --npu "$NPU_OUT" --cpu "$REFERENCE_OUT" --cuda "$REFERENCE_OUT" \
      --aclnn-library-sha256 "$ACLNN_LIBRARY_SHA256" --opp-manifest-sha256 "$OPP_MANIFEST_SHA256" \
      --npu-library-sha256 "$LIBRARY_SHA256" --json "$SCORE_JSON" --markdown "$SCORE_MD"

These must be independently selected expected hashes, not values copied from an
unverified row. The scorer can run off-device and does not pretend to re-open remote vendor paths locally.
For a single-row smoke, the scorer retains the 500-row denominator: unavailable rows are NOT_SCORED, not dropped.
Historical l0op/raw runs remain in separate output directories and require an explicitly matching diagnostic
build and --backend selection. They are never a recovery path when ACLNN returns an error or crashes.

### Optional actual access observation for ACLNN smoke

Add --capture-vendor-access to the ACLNN runner for a bounded fresh-process smoke, for example
--start 0 --end 1. Only ACLNN permits this option.
Static manifest validation finishes first; then all input generation/transfers and a device synchronization
finish. The helper enumerates directories before creating watches, opens Linux inotify watches on every vendor
directory immediately before kit.lstm, synchronizes the forward, drains IN_OPEN/IN_ACCESS events, reads matching
vendor/candidate-entry mappings from /proc/self/maps, and closes the observer.

Receipt vendor_access_trace contains relative file paths/event masks, matching process mappings, observation
boundaries and observer PID. The helper never hashes vendor files while watches are active. Queue overflow,
unsupported platform/libc, invalidated watches, malformed events or a failed /proc read explicitly fail the row.
There is no silent fallback or partial-success trace after observation loss.

These are filesystem-access and process-map observations, not kernel-dispatch proof. inotify does not identify
the accessing PID, other processes can generate events, and caching/coalescing can suppress repeated accesses.
Run the first smoke in an independent fresh process and retain the separate dispatch evidence. Zero observed
events is recorded honestly, not converted into a positive kernel-loading claim.
Linux event ABI and constants follow the upstream
[inotify UAPI header](https://raw.githubusercontent.com/torvalds/linux/master/include/uapi/linux/inotify.h).

Reference supports --idx; both runners support zero-based --start/--end (end exclusive).
Existing cases cannot be overwritten. Resume only after reconciling the previous process/failed row,
using a fresh output directory for retries. Memory admission failures, timeouts, invalid receipts and missing rows
are not precision passes. Reference outputs alone can exceed 56GB; budget disk/host memory and supervise timeouts.

Unflattened y/h_n/c_n outputs are persisted as FP64 only after device calculation. Reference NPZs also save
NaN/+Inf/-Inf masks; scoring checks their contents. Receipts are idxNNNN-{cpu,cuda,npu}.json.
Fixed denominators are 500 rows/1500 slots including empty-shape checks; missing work is never dropped.

## Local validation boundary

CPU tests cover the immutable-source manifest, full CSV metadata, 52 historical input hashes in local fixtures, BF16 snapping,
special values, exclusive writes, immutable sources, negative admission and backend isolation.
This is harness validation, not 500 LSTM executions. No complete 500-row l0op/ACLNN device acceptance is claimed.

Current default-route smoke snapshot (2026-09-16): idx0 passed all three output slots; idx1 and idx14
processes terminated with SIGSEGV; idx2 returned ACLNN API161002. The latter three are NOT_SCORED execution
failures, not numerical FAIL. Complete 500-row forward validation is not finished. Per-run build/library/manifest
receipts remain necessary to bind these observations to an exact candidate; this status paragraph is not such a receipt.

Local validation on 2026-09-16:44/44 tests passed in 3.514s, including discovery from an unrelated working
directory. Python3.14.2/Torch2.13.0/NumPy2.5.1 were used for these CPU-only tests, not for the qualified
GPU reference computation. See local-validation.json for the evidence boundary and immutable manifest hash.
The nine additional checks cover ACLNN entry/vendor identity, required options, complete file inventory,
tampering, unsafe paths/symlinks, and enforcing all three independently selected hashes during scoring.
Eight further mocked checks cover the access observer: parsing, overflow/invalidation, platform rejection,
watch setup failure, maps filtering, explicit ACLNN scope and file-descriptor cleanup. No real Linux
inotify capture was executed in these local macOS tests; actual smoke observation is a separate evidence tier.
The latest three checks verify that ACLNN admission errors stop without retry/importing a diagnostic backend,
the primary documented commands include all identity parameters, and synthetic SIGSEGV/API161002 receipts are
NOT_SCORED execution failures rather than numerical FAIL. Runner and scoring implementation bytes were not
changed for this documentation/test update.
