# A2/A3 formal implementation experiment ledger

Base: d92d077bcdc25e212357fbd1358f7d781a6b7469.
Branch: feature/union-sparse-meta-a2a3-simd. Existing A5 PR is unchanged.
A2 host: chenlinxin@179.166.1.3, Ascend910B3 physical7 correctness / physical5 performance.

Entries below are chronological checkpoints, including rejected and superseded
results. Final status is in the last section and
[IMPLEMENTATION_VALIDATION_A2A3.md](IMPLEMENTATION_VALIDATION_A2A3.md).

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

Historical base clarification: early remote candidate builds retained Git HEAD
`57404411645370ced18dae5d20efa76058c68b3e` while receiving the evolving operator
sources as a patch. References to b846/aa6 development in the chronological
tables identify implementation checkpoints, not clean build HEADs. Each retained
`base_commit.txt` is the ACTUAL build HEAD and `source.diff` includes all changes
from it. Final resident/stream/preprocess candidates used actual aa6 HEAD.
The clean aa6 release binary matches dispatch_v1 exactly; the clean c9 release
matches dispatch_vector exactly. The machine-readable EVIDENCE_CATALOG records
actual bases and source/binary hashes without inferring them from candidate names.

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

## Clean c9e9e304e release and evidence corrections

- Clean release_v2 kernel SHA256 matches dispatch_vector exactly:
  f0f77820aee323838e5a19e9ef573e25def17f5e529b053e20856a6f121a8fa8.
  ENABLE_MSSANITIZER=FALSE in the formal release CMake cache.
- Fresh-wheel original287 tests were rerun with explicit package alias/vendor
  binding (verify_pytest_vendor.py): A2 192.34s, A5 32.72s, both passed with
  before/after package paths and binary hashes. Original tests' preference for
  a shared cann_ops_nn package made the earlier unbound invocation insufficient
  to establish the precise tested wheel. Independent357 and benchmark scripts
  already bind their private vendor and import custom directly.
- New release independent357, native ACLNN, actual2164269640-byte full compare,
  and66x50x2 repeatability all pass. The large-output check31.74s includes an
  explicitly logged first C++ JIT build, not steady-state operator latency.
- dispatch_vector_san instrumented candidate:36 checks (four tools x nine cases)
  pass,108 active clean kernel checks plus full independent output comparison.
  audit_simd_sanitizers.py checks BOTH run and tool logs, rejects ignored tools,
  and records provenance. Error-level logging does not establish absence of
  redundant-sync warnings; older raw warning logs remain retained.
- New full237 paired configuration rounds: input64 0 gains/8 regressions;
  input256 0/7; output16KiB 0/0. Keep input128/output32KiB. These three rounds
  compare the combined final backend, not the old table/tree checkpoint.
- A3 c9 full target package compiles; hardware unavailable. A5 c9 complete
  package/wheel,287 bound tests and six true-dump cases in both windows pass.
  A5 object, kernel metadata and tiling library SHA match aa6 exactly.
- Mechanism correction: all six padding_reuse gains have padding_ratio=0.
  The9–10% full-candidate gains are measured, but attributing them to fewer
  padding fills is NOT supported. Compiler/layout effects are not isolated.
  The real padding-reuse behavior still writes every public output element.
- Final quiet237 windows and true-dump windows run sequentially on physical5,
  using the same fresh private wheel for all three vendors. Extra72 count guards
  (K capacity512/513 with actual17/129/257, mixed or two active rows) will check
  resident dispatch beyond full-count inputs after the quiet window completes.

Final c9 quiet237 pair completed on physical5, same fresh release_v2 wheel for
every vendor:208 stable gains/0 stable regressions vs provisional tree;
44/0 vs release_v1. Six complete input/vendor/order runs all pass full outputs.
Reports: final_v2_vs_tree.json and final_v2_vs_release_v1.json. The earlier
release_v1 empty-input regression is not reproduced by this final comparison;
its cause remains unestablished and its raw windows are preserved. Real-dump
six-case windows,72 count guards and true-prefill per-core profiling are the
remaining performance decisions at this checkpoint.

## True-prefill profile and count guard checkpoint

- Clean c9 real dump six cases:6 stable gains/0 regressions vs provisional
  tree, both fresh quiet windows complete, full outputs pass.
- Additional72 count-capacity guards vs release_v1:26 stable gains/0
  regressions. Actual17/129/257 and two-active-row cases pass full outputs;
  no speculative utilization restriction or second input preprocessing added.
- Actual true dump Y8/W8/K513 BasicInfo:8722.080us,40 AIVs. Per-core hardware
  times1377.091..8726.421us, skew6.33685, mean7720.465us; weighted scalar93.967%.
  CPU accounting of the actual input gives contiguous core E11024..209304;
  hypothetical strided core E181848..185848. These E counts are measured input
  accounting, NOT measured strided latency. The core-time mean is an idealized
  load-balance bound, NOT a speedup promise.
- This NEW A2 real-profile evidence justifies evaluating single-request
  interleaved group assignment. It does not repeat an unconditional A5 swizzle
  without evidence. Multi-request input retains contiguous intervals and
  sequential metadata windows. No atomic, prefix workspace, extra kernel or
  public-contract change is added.
- strided_b1 candidate: actual base c9e9e304e + retained source.diff; macro
  STRIDED_B1=1. Added27 precision cases cover two heads, head wrap, partial
  effective groups, hidden storage poison and large-L paths; all precision now
  totals384. Planned acceptance is309 identical inputs (237 +72 count guards)
  plus six real cases, both order windows. Candidate remains unaccepted until
  those checks complete; prior three no-gain rounds do not terminate work after
  a new measured bottleneck is found.

## Single-request load balancing and short-tile hardening

- Actual base c9e9e304e, strided_b1 source.diff retained. Independent precision384
  and72x50x2=7200 stress calls pass. Acceptance309 paired windows:12 stable
  gains/0 regressions; true dump six paired configurations:6 gains/0 regressions.
  Keep interleaved ownership only for B1 and G>=usedCore; packed multi-request
  metadata continues using contiguous intervals. No output-contract change.
- Source inspection found that output16KiB/Y128 uses32-block chunks but the
  final CompareScalar reads64 lanes, beyond the initialized aligned table tail.
  strided_tail stages only such a final comparison in the dead input buffer,
  zeroes unused lanes, and leaves GatherMask's true length unchanged. This is
  a correctness hardening, not a claimed speed optimization. Precision384 passes.
- a5f0eb651 freezes strided ownership, tail hardening and expanded validation
  tools. Formal release_v3, A3 target build and A5 regression are in progress.
  Candidate convergence and final gates will be recorded after completion.

- Three post-interleave tuning rounds, each384 precision and309 full paired
  performance cases: strided_w64 0 gains/16 regressions; strided_w256 0/15;
  strided_o16 0/5. Retain window128/output32KiB. Exact source snapshots precede
  short-tile hardening; the hardening is separately compared on all309 inputs.

- strided_san44 instrumented checks completed: all pass, including headwrap and
  unaligned count/idx ownership. This is the pre-tail-hardening checkpoint.
- Reproduction strided_o16_san/tail_repro/initcheck_compact_tail confirms
  ERROR: uninitialized read of size120, despite complete precision passing
  and process exit0. Keep raw logs; tool exit0 alone is not a pass.
- strided_tail (a5f0eb651 code) precision384 and7200-repeat formal package pass;
  full309 A/B shows0 gains/5 stable regressions vs strided_b1. Cause is not
  isolated (these windows overlapped other task activity); not accepted as
  final. Its partial48-case audit and planned quiet finalization were stopped
  when superseded; partial tool logs are NOT a completed gate.
- strided_pad64 candidate replaces scratch staging with64 extra initialized
  table lanes. These256 bytes plus bitmap are charged to the real UB dispatch
  budget; fallback still covers shapes that no longer fit. Table initialization
  is vectorized; last rounded comparison cannot reach bitmap/uninitialized UB.
  New precision, short-tile tools and quiet windows are required before keep.

## Final6457722a1 formal-package performance gate

- strided_pad64 normal.o20f56473640a0c7f53147f4c9bff546c85e70ed95bc1bc5a0af463bb451fe8b1;
  freshrelease_v4 exact6457722a1 has SAMEkernel+JSON and same wheel3/4operator
  CPP/PY sources, but WHOLE tiling SO differs: kernel-only build d8d1eb1ca243...
  vs full package550e311a4dab.... binary_equivalence.json recordsFALSE. Do not
  treat the complete vendor as byte-equivalent or reuse whole-call performance.
- Candidate quiet309 vsTree:265gains/2regressions; vsstrided_b1:1/0. Two small
  count17 guards (K513/W8/Y8or16) formally regressed7-14%. Their purekernel
  singlecaptures on physical7 did not show the same direction:53.34vs58.78us,
  57.22vs61.12us. Cause unestablished; not blamed on scheduler/codegeneration.
- Freshcanonical formal package/privatewheel4 was therefore fully remeasured
  against frozenTree on physical5, with NOotherownbuilds/profilers/perfs. Every
  run checks full outputs, warmup5/repeat50/3groups, two oppositeorderwindows.
  canonical_v4_quiet309:265stablegains/0regressions; canonical_v4_real6:6/0.
  The earlier candidateguard regressions are not reproduced; preserve history
  without asserting a causal explanation for the change.
- TrueY8 W8 K512/513 formal7.54-7.57/7.72-7.73ms; W16K512/5137.51/7.67ms;
  W32K512/5137.70/7.81ms. Same-window tree24.58-30.31ms; speedups3.26-3.91x.
  These are formalcall measurements, NOTGBSAattention/TPS or A5speedup.
- Fresh645 release_v4 bound287PASS191.45s, independent384PASS,7200repeatedcalls
  PASS,nativeACLNNPASS,A3fulltargetcompilePASS. A5same645 freshpackage/wheel,
  bound287PASS56.55s, real6bothwindowsPASS; A5kernel/json/tilingstillidentical.
- Three final configuration rounds use a kernel-only pad64_base baseline and
  kernel-only candidate vendors consistently (NOTmixing fullpkgvsopkernel
  tilingprovider as a configuration variable). Final48+4instrumented checks,
  stronger actualH5largeaddress execution and profiles are still pending here.

## Final acceptance and convergence (6457722a1 / release_v4)

- All final gates complete: bound287, independent384,72x100=7200 repeated
  complete-output calls, nativeACLNN and actualH5large-output comparison pass.
  The large run writes10,821,348,200bytes and compares2,705,337,050int32s,
  including nonzero mask data at byte8,589,969,916 and2,684,365,440 mask elements.
  Its5.440s elapsed includes allocation/CPU comparison, not steady kernel time.
- Exact645 instrumented final_pad64_san:4tools x12cases=48 checks/144 active
  clean launches. final_pad64_o16_san shorttail:4checks/12clean launches.
  Both audits pass with full precision and no ignored sanitizer/no ERROR.
  Error-level logging is not a claim that redundant-sync warnings are absent.
- Controlled final-source configuration rounds use kernel-only pad64_base on
  both sides of each build comparison, same fresh formal wheel,384 precision
  and309 identical full-output paired cases: pad64_w64 0gains/9regressions,
  pad64_w256 0/15, pad64_o16 0/2. Reject all; retain input128/output32KiB.
  Configuration exploration ran on separate batch cards alongside card7 tools;
  canonical final-package acceptance was separately run quiet and has265/0.
- Final normal binary profiles all have dumped.o SHA20f56473640a... matching
  the package. Real Y8/W8/K513:BasicInfo7813.340us,40AIV; hardware per-core
  7605.185..7813.610us,skew1.027,scalar93.99%,vector0.57%. Earlier c9 contiguous
  core skew6.337 is removed; scalar membership/input work remains dominant.
  This separate capture is not substituted for canonical paired timings.
- Synthetic G64:324.320us; B4097 with4096 empty-prefix requests/G64:598.380us;
  single G1:32.880us with1AIV. These expose metadata/low-parallelism costs;
  single profiles do not prove an additional prefix-kernel strategy wins.
  GM/UB raw fields and per-core ratios are preserved without summing bandwidth.
- Final normal package real6 forward/reverse recheck after all candidate/tool
  work passes again. Canonical309 and real6 independent A/B remain the speedup
  evidence:265/0 and6/0, respectively. FINAL_GATES.json verifies all datasets,
  binary provenance, tool launch counts, profiles and actual large allocation.
- A3 exact645 full ascend910_93 package compile passes; no hardware results.
  A5 exact645 full package/private wheel:287 tests and real6bothorders pass;
  object/json/tiling hashes stay identical to previous A5 rebuilds. ArchiveSHA
  90abee43cfb9f8f1daff22998015ebe30e89957bca1bca421ab0c110197b0a94.
- Work is converged for the evaluated A2 candidates, not globally optimal.
  A3 independent hardware acceptance, official ATK snapshot/DC50 and GBSA
  attention/TPS remain unavailable; no interface or existing A5 PR changes.
