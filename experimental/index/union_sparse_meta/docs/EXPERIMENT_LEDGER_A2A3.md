# A2/A3 formal implementation experiment ledger

Base: d92d077bcdc25e212357fbd1358f7d781a6b7469.
Branch: feature/union-sparse-meta-a2a3-simd. Existing A5 PR is unchanged.
A2 host: chenlinxin@179.166.1.3, Ascend910B3 physical7 correctness / physical5 performance.

| Candidate | Diff / validation | Decision |
|---|---|---|
| 1d1c32c89 | Arch22 registration, packed metadata scan and integer tournament; init signature mismatch in A2 build | Rejected compile, log union_sparse_meta_a2a3_build_ascend910b.log |
| 23dfe37cd | Init signature corrected; A2 binary/package build succeeds, isolated installation succeeds | Compilation evidence only |
| initial DMA | First actual NPU invocation faults; device plog identifies MTE unaligned UB address. Metadata slices had stride129 int32 | Reject; retain exact3 log and exception dump |
| cc20fbb6f / 574044116 | Scalar diagnostic fallback; first compile needed non-const output GlobalTensor. Subsequent invocation completes but full indices differ | Reject; scalar GM writes are not the production solution |
| aligned DMA + semantics | Metadata stride136, n<=128; mask buffer128; explicit pipeline events; group q start includes local offset; causal uses full effectiveQ; request effectiveKV ID filtering; host restrictions aligned to A5 | Minimal NPU W8/16/32:3 passed; full regression running. Not a performance baseline yet |

Raw logs currently retained under /home/chenlinxin/fzy/union_sparse_meta_a2a3_*.log.
Independent remote checkout: /home/chenlinxin/fzy/union_sparse_meta_a2a3_build.
Isolated installation: /home/chenlinxin/fzy/union_sparse_meta_a2a3_install.
Isolated Python wheel: /home/chenlinxin/fzy/union_sparse_meta_a2a3_torch_install.

No A3 hardware results, formal perf results, sanitizer acceptance or convergence claim yet.
## Tiled integer-tree checkpoint

- Packed baseline after alignment/metadata fixes: existing full suite 287 passed (169.15s).
- Runtime UB budget, 32 KiB output ping-pong, Brcb Y8/16, Duplicate Y128,
  vector padding, sequential request progression, int64 output/address arithmetic.
- Tiled full suite: 287 passed (168.92s).
- Independent per-query reference: main315 + edge42 cases, both public wrapper
  and direct formal extension/ACLNN invocation, all three complete int32 outputs.
- All Y/W and K16/17/128/129/512/513/1025, filtered/duplicate/single/switch inputs;
  B4097, effective lengths, G0, disjoint inputs and IDs above2^24 included.
- Actual large-output execution: U4194321, Y128, output2164269640 bytes;
  all541067410 int32 values compared, passed on physical7 (1.445s including checks).
- Candidate snapshot: remote results/tree/ binary + host + SHA256SUMS.
- Performance forward/reverse windows running; no algorithm dispatch accepted yet.

## Candidate isolation correction (2026-10-31)

Copied run-package `set_env.bash` contains an absolute path to the original
installation. The first candidate runs therefore loaded the frozen tree binary,
despite different candidate binaries being built correctly. Those candidate
precision/performance/profile records are INVALID as candidate evidence, retained
under `results/invalid_vendor_path_20261031/`. The frozen tree runs remain valid.

The runner now explicitly sets the candidate vendor and library paths. The
precision/performance harness binds that vendor again after torch_npu plugin
import (plugins prepend their own OPP) and before device initialization. Every
new JSON records the resolved vendor and SHA256 of kernel object, kernel metadata
and tiling library, with an assertion on the selected vendor.

| Candidate | Exact algorithm difference | Verified evidence / decision |
|---|---|---|
| tree / 63a2d05b1 | Runtime UB, packed input, generic exact integer tournament, tiled ping-pong writer | 287 original +315 independent main +42 edge; actual >2GiB output, all full outputs pass;87 forward/reverse baseline complete |
| table_v1 / macro1 | Row duplicate skipping, integer membership table, scalar ascending L scan, otherwise tree | Corrected-path315 main +42 edge pass; complete87 forward/reverse in progress; not accepted dispatch |
| resident_v1 / macro2 | Exact finite-normal float-bit order keys, resident four-way MrgSort when complete double buffer fits UB; otherwise tree | Corrected-path315 main +42 edge pass; K513/W8 resident capacity covered; complete perf pending |
| stream_v1 / macro3 snapshot | Leaf32, suspended four-way merge cascade, hardware consumption counts, aligned suffix compaction, cross-tile membership accumulation | Corrected-path315 main +42 edge pass; first priority sample slower than tree, not accepted |
| pre_tree / macro4 | Once-per-row full DMA and integer filtering/deduplication in bounded resident UB; tree consumes compacted IDs | Corrected-path315 main +42 edge pass; priority A/B in progress |
| pre_table / macro5 | Resident dedup input + EQ(int32,0) vector bitmap and integer set-bit enumeration; bit31 remains integer | Corrected-path315 main +42 edge pass; priority A/B in progress |
| pre_resident / macro6 | Resident dedup input, overlap-safe in-place proposal repacking/expansion; reduced proposal run length | Corrected-path315 main pass; edge/perf in progress |
| pre_stream / macro7 snapshot | Resident dedup input plus fixed40KiB suspended proposal cascade when both fit | Corrected-path315 main pass; edge/perf in progress |
| stream_v2 / macro3 current | Cascade leaf selected32/64/128/256 from runtime UB and W; no public shape restriction | Corrected-path315 main pass; edge/perf pending |
| pre_stream_v2 / macro7 current | Resident input only when minimum cascade also fits; remaining UB determines leaf size | Corrected-path315 main pass; edge/perf pending |
| bitmap_v1 / macro9 | Raw windowed input + integer EQ zero bitmap; removes scalar L scan without extra input preprocessing | Corrected-path315 main pass; edge/perf pending |

Exploratory single-case (Y8/W8/K512,G64,random; physical5; formal ACLNN launcher
event including allocation; warmup5/repeat50/3 groups): tree995.23us,
table655.78us, resident773.20us, leaf32 streaming1381.27us,
pre_tree1131.58us, pre_table684.15us, pre_resident949.86us,
pre_stream1492.36us. These are ONE WINDOW, ONE SHAPE, not adoption evidence.
All corresponding raw3 samples, exact inputs/seeds, outputs, SHA256 and vendor
paths are retained in `results/*_quick.json`.

The true dump SHA256 supplied by the user is
`c45b24bc2c8ab3d868b63f849c902dbbffd0b326f29f2936c34895df9f3fa7ef`.
Transferred unchanged to A2 and the newly supplied A5 host
`bartonfang@179.223.2.2`. A5 environment: CANN9.2.0-beta.2,
GDN/venv Python3.12, torch2.12.0+cpu/torch_npu2.12.0, physical4.
No A3 hardware, GBSA end-to-end, sanitizer or convergence claim is made.

## Formal candidate evaluation, second checkpoint

All following candidate runs use the asserted vendor and binary SHA256 records.
Inputs, full-output precision comparison, warmup5/repeat50/3 groups and reversed
second windows remain unchanged. NPU event time includes the formal launcher and
allocation; kernel time is reported separately by msprof.

| Candidate | Precision | Complete paired evidence | Decision |
|---|---|---|---|
| table_v1 |315+42|87 cases:67 stable gains,7 regressions|Reject unconditional dispatch: overlap regressions up to about20%|
| resident_v1 |315+42|87 cases:17 gains,12 regressions|Reject unconditional resident vector merge; packing/decoding dominates several inputs|
| stream_v1 |315+42|87 cases:4 gains,70 regressions|Reject leaf32 cascade; retain source snapshot|
| pre_tree |315+42|14 priority cases:3 gains,7 regressions|Reject general preprocessing; random/unique regress|
| pre_table |315+42|14 priority cases:13 gains,0 regressions|Useful intermediate, compare against raw fused table before adoption|
| pre_resident |315+42|14 priority cases:5 gains,5 regressions|Reject unconditional preprocessing plus resident merge|
| pre_stream |315+42|14 priority cases:3 gains,10 regressions|Reject unconditional preloaded cascade|
| stream_v2/pre_stream_v2 |315+42 each|8-case calibration paired windows complete|UB-adaptive leaf32..256 evaluated; not production default|
| bitmap_ws0 |315+42|8-case calibration complete|Integer zero bitmap helps, no global scratch|
| table_fused |315+42|87 cases:84 gains,0 regressions;45 K16/17/128/129/1025 guards:38 gains,0 regressions|Promising. Fused row-window scan avoids per-ID cursor-array and modulo overhead|
| fused_causal |315+42|87 cases vs fused table:39 gains,6 regressions, all six Y128/unique|Reject unconditional causal-range writer; evaluate width-specific dispatch|
| causal_w64/w256/o16/b128 |315+42 each|Full87 paired tuning windows running|No adoption before paired results|
| table_compact_v2 |FAIL main and edge|No performance acceptance|Full-output comparison caught wrong compacted indices, including short tails; no production dispatch|
| table_compact_v3 |Pending|Round CompareScalar bitmap generation to64 lanes; exact GatherMask input length remains n|Tail correction under verification, not yet a proven diagnosis|

`table_fused_all_comparison.json` preserves the initial baseline comparison.
The generic compare runner initially reused performance filenames for the next
round. It now archives any prior JSON/log before reuse and supports a unique
phase suffix. Final acceptance will rerun paired baselines under unique names;
the initial table-fused summary alone is not the final raw-window evidence.

The CPU reference cache stores only independently computed expected arrays,
keyed by reference source, full exact CPU inputs, shape/attributes and numpy
version. Every invocation still compares all three complete NPU outputs. It
does not cache NPU results or change timing parameters.

Actual A2 table_v1 profiling: all five BasicInfo/PipeUtilization/Memory/MemoryUB/
ResourceConflictRatio captures complete. Dumped aicore object SHA256 matches the
selected installed binary. GBSA G64 uses40 AIVs, kernel about662.64us; scalar
ratios around96.8–97%, vector around0.08%. Two groups on some cores versus one on
others explains an expected near2x work skew. Final selected backend profiling
is still required. A2 SDK source explicitly marks Scatter unsupported; no
unsupported vector-scatter membership implementation is assumed.

New A5 host validation complete in its private installation: original287 tests
passed42.87s. Unchanged real dump, Y8/W8/K513 append-current convention: full
three-output comparison passed, wrapper event median2.201741ms, three groups
2.195095/2.201741/2.241192ms. This is a new server/runtime and is not comparable
to historical sub-millisecond results on the previous A5 environment. Private
readable CANN build view is used only for ASCEND_HOME_PATH; runtime OPP remains
the original toolkit, avoiding a separately recorded failed stock-op registry
configuration. Logs retained in the A5 dedicated regression directory.

Frozen A2 tree true-dump six cases (Y8,W8/16/32,K512/513) passed full comparisons
and both windows. This dump is never rebinned to Y16/128. Final optimized dump
windows, four sanitizer tools, final A3 target build and convergence remain open.

## Formal release aa6b85cde and final-candidate checkpoint

The entries above are chronological checkpoints, not current acceptance status.
The authoritative A2 result root is
`/home/chenlinxin/fzy/union_sparse_meta_a2a3_results`; each candidate directory
contains its base commit, exact source diff/archive, kernel and tiling hashes.
Stable improvement/regression requires the entire three-sample envelope to
exceed 5% in BOTH independent order windows. All timed cases first compare the
three complete int32 outputs, including padding, with the independent reference.

| Candidate / base | Precision | Paired windows | Decision |
|---|---|---|---|
| table_compact_v3 / b84670762 development |357 pass|87:41 gains/0 regressions vs fused_causal;45 guards:41/0|Retain integer zero bitmap + GatherMask compaction after the rounded-64 comparison fix; this is not Gather-based token-mask broadcasting|
| causal_w64/w256/o16 / b846 development |357 each|87 vs fused_causal:0/9,0/0,0/0|Discard tuning without >5% confirmed benefit|
| causal_b128 / b846 development |357|87:6/0|Retain Brcb Y128; full-operator evidence, not microbenchmark-only|
| compact_b128 / b846 development |357|87 vs compact_v3:6/0|Retain combined implementation|
| compact_legacy / b846 development |357|87:6/42|Reject unconditional legacy causal writer|
| dispatch_v1 / aa6b85cde |357|87 vs provisional tree:80/2;45 guards:37/0;24 held-out completed|Retain conservative on-device table/tree dispatch, subject to final quiet-window guard check|
| dispatch_w64 / aa6b85cde |357|Complete156:0 gains/17 regressions vs dispatch_v1|Discard, round1_comparison.json|
| dispatch_w256 / aa6b85cde |357|Complete156:0/3|Discard, round2_comparison.json|
| dispatch_o16 / aa6b85cde |357|Complete156:0/6|Discard, round3_comparison.json|
| release_v1 / aa6b85cde |Original287 + independent357 + native ACLNN + actual >2GiB output pass|Quiet complete156:138 gains/1 regression vs provisional tree; real dump6:6 gains/0 regressions|Reproducible packaged checkpoint; empty Y8/W8/K513 formal-call regression remains open, do not claim blanket performance acceptance|
| padding_reuse / aa6b85cde + exact snapshot |357|Complete156 vs release_v1:6 gains/0 regressions|Candidate retained for final verification: six Y128/unique cases improve about9–10%; full public padding still written|
| resident_final/stream_final/pre_stream_final / aa6b85cde + snapshots |357 each|Extended237 cases (complete156 + large-L fallback81) running|No new vector path enabled without complete comparison|
| pre_tree_final/pre_resident_final / aa6b85cde + snapshots |Running|Extended237 planned|Recheck resident preprocessing on large-L fallback; do not infer dispatch from test labels|
| resident_bulk / aa6b85cde + snapshot |Not yet checked|Pending|Experimental vector-zero proposal padding instead of scalar zero stores; not production default|

Additional release evidence:

- `release_v1/`: fresh package, fresh isolated wheel, exact LF source archive,
  CMake cache and SHA256; original287 passed197.09s; ACLNN example reports success.
- Actual output2164269640 bytes, including an exactMask larger than2^31 bytes:
  all541067410 int32 values compared, passed; no sparse-only check substituted.
- `release_v1/determinism.json`:54 shapes x50 public +50 formal invocations =5400
  calls; full independent-output comparisons passed on physical6. This is our
  repeatability stress, not an official ATK DC50 certification.
- `dispatch_v1_san_final_audit/`: instrumented memcheck/synccheck/racecheck/
  initcheck x5 targeted cases,20 checks passed, three active clean launches per
  case. Earlier uninstrumented ignored-tool runs are not acceptance evidence.
- `profile_and_sanitizer_summary.json`: actual final-binary GBSA G64 kernel
 1004.840us provisional tree ->323.360us dispatch;40 AIVs. Weighted scalar ratio
 97.735% ->92.471%; vector0.0454% ->0.5948%. Scalar work remains the bottleneck.
 Seven metric captures succeeded. PipeTimeline rejects its metric on this
 platform despite exit0; explicitly unavailable, not a pass or inferred ratio.
- `a3_release_v1/`: full ascend910_93 package compilation passed. No A3 hardware
  precision, sanitizer or performance claim.
- A5 dedicated `final_aa6b85cde/`: fresh latest-source package/wheel,287 passed
 95.18s; true dump Y8 x W8/16/32 x K512/513, both windows and full outputs pass.
 Formal and Python-wrapper times are distinct; do not compare the earlier
 wrapper2.20ms with the new formal-launcher timing as a kernel speedup.

Focused empty-input diagnostics and BasicInfo profiling are retained. Pure
kernel empty8 is13.52us tree vs13.18us dispatch; empty16 is17.70us vs16.52us.
Formal-call timing includes output allocation and ACLNN setup and still needs
its final-window check. No causal explanation is asserted from these numbers.
The common zero-workspace tree diagnostic did not establish a workspace-related
cause; the original provisional comparison is preserved.

ATK source metadata identifies26.9.8, not the requested26.9.24snapshot. CANN
mssanitizer26.2.0 checks above are independently identified. A real GBSA attention
end-to-end run additionally needs the consumer vendor and full Q/K/V dump;
the supplied indexer-ID tensor alone is not an attention/TPS benchmark.

## Large-L fallback decision

All candidates below use aa6b85cde plus their retained exact source snapshots,
357 precision cases, and the SAME237 inputs in two50x3 timing windows.

| Candidate | Base comparison | Stable gains / regressions | Decision |
|---|---|---|---|
| resident_final |release_v1|47 /137|Reject unconditional selection; large-L random/disjoint shows useful20–40% gains, overlap still regresses|
| stream_final |release_v1|15 /165|Reject unconditional suspended streaming path|
| pre_stream_final |release_v1|26 /179|Reject unconditional preprocessing + streaming|
| pre_tree_final |release_v1|32 /187|Reject unconditional resident preprocessing + tree|
| pre_resident_final |release_v1|36 /146|Reject unconditional resident preprocessing + vector merge|
| resident_bulk |release_v1|49 /130|Bulk vector proposal-zero evaluated, still unsuitable as unconditional algorithm|
| dispatch_vector |padding_reuse|38 /0|Retain conditional resident merge ONLY if table cannot fit UB, declared entries>=512 and both complete proposal buffers fit; otherwise prior table/tree selection|

`dispatch_vector_accept_comparison.json` contains all237 identical-input rows,
raw-window references, per-case union/padding/output statistics and decisions.
No NPU-to-CPU algorithm selection, benchmark-label dispatch or new shape whitelist
is introduced. Default algorithm15 uses the accepted conditional path and bulk
proposal zero; writer remains Brcb and causal partition with padding-slot reuse.
Three new full237 configuration rounds (input64, input256, output16KiB) are
running against this combined checkpoint; prior release_v1 tuning rounds are
not substituted for the new version's convergence check. Instrumented checks
now additionally target resident random/overlap, bit31 with large legal IDs,
and repeated padding-slot reuse across groups.
