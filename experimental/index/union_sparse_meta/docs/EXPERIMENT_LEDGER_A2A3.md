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
