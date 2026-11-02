# UnionSparseMeta A2 optimization — 2026-11-02

Base implementation: 6457722a1; source branch starts from c782ae2dd (documentation only afterward).
Baseline install: /home/chenlinxin/fzy/union_sparse_meta_a2a3_results/installs/release_v4.
Baseline kernel SHA256: 20f56473640a0c7f53147f4c9bff546c85e70ed95bc1bc5a0af463bb451fe8b1.
Task root: /home/chenlinxin/fzy/union_sparse_meta_a2_optimization_20261102.
Local branch: perf/union-sparse-meta-a2-vector-20261102. No A5 PR mutation.

| Candidate | Exact intent | Precision | A/B | Profile | Decision |
|---|---|---|---|---|---|
| s1_fast1 | UB base reuse, unsigned ID bound, row/window local state; unroll1 | pending | pending | pending | pending |
| s1_fast2 | Same, unroll2 | pending | pending | pending | pending |
| s1_fast4 | Same, unroll4 | pending | pending | pending | pending |

Every candidate must use a separately built kernel and isolated install. Existing run_example-only A/B from the investigation is invalid and excluded.
Acceptance: full three int32 outputs including padding; warmup5/repeat50/3 groups; forward/reverse windows >5% stable benefit without >5% stable adjacent regressions.

## Completed and active evidence (intermediate; defaults remain disabled)

- s1_fast1/2/4: 384/384 full-output precision each. W8 real K512/513 two windows: baseline ~7.60/7.70 ms; unroll1 ~6.50/6.64, unroll2 ~6.43/6.56, unroll4 ~6.22/6.29 ms. Unroll4 best primary.
- s1_fast4 acceptance: 309 specs, 4 complete windows, 136 stable gains but **12 stable regressions**, all large logical-KV/W16/32 overlap cases (~9–11%). Reject unconditional adoption; raw comparison retained. No claim that scalar stage cleared guards.
- s2_vector1: discard correctness. K129 tail compare consumed stale bitmap because dav_c220 comparison count rounds down to complete 64-lane repeats. Encode input initialized and round compare to64 while compressing actual n.
- s2_vector2: corrected compare. Precision384 + boundary51 pass. Real6 cases 6 stable gains/0 regressions; W8 K512 ~3.49ms andK513 ~4.20ms versus7.6/7.7ms. Provisional, not default.
- s2_vector3: log2(W) segmented OR steps and stop after last nonzero sorted tile. Precision384 pass. Real6 cases 6 stable gains/0 regressions. W8 K512 2.694/2.715ms, K513 2.990/2.957ms; ~61–64% gain versus original. W16/32 still scalar fallback. Guard suite not completed for this tag.
- s2_vector4: reuse pack/reduce helpers and prune completely empty 128-ID runs. Precision384 pass. Real and309-spec windows active.
- s2_vector5: discard correctness. Streaming on Y128 processed128 pairs into writer tile smaller than128, overwriting pair-buffer slots. Fixed root reduction to min(128,actual writer tile).
- s2_vector6: fixed streaming output batch size. Precision384 pass. Real windows active.
- s2_vector7: additionally initialize all bitmap halfwords and rounded compaction temporary tails for sanitizer-visible reads. Release/instrumented builds active. No performance/correctness acceptance claimed yet.

All NPU results above use the complete public three-output contract (padding included). Simulator wall time is never used as NPU latency. Install hashes and exact source archives reside under remote results/<candidate>/. Separate hardware cards are used for concurrent precision/performance; final acceptance will be repeated with the selected configuration. A5 regression host accessible; its designated card4 currently has another user's combine benchmark, so no A5 timing is attempted concurrently.

## Vector/pipeline rounds and revised decisions

| Tag | Change / measured evidence | Decision |
|---|---|---|
| s2_vector7 | All384+51 precision; instrumented48 checks executed; strict raw-log audit FAILS initcheck in10 cases despite zero exits. Earlier clean claim retracted. Unrestricted vector+stream full309 windows:176 gains,81 regressions | Reject unconditional dispatch; keep correctly implemented experimental stream |
| s2_vector8 | Avoid scalar cursor priming and duplicate first-window GM reads. Precision384; real6 vs7:4 gains/0 regressions | Keep dataflow change provisionally |
| s3_vector9 | Aligned batch append into writer tile; <=7 scalar tail elements instead of flushing every128 keys | Precision384; real W8 vs4 two stable>5% gains (~2.4/2.6ms); keep |
| s3_dispatch10 | Conservative streaming region, still dynamic width | Precision384; full309:200 gains/38 regressions; not default |
| s3_static11 | Internal W8/16/32 tiling keys and compile-time W, same dynamic B/H/K/seqlen | Precision384; full309:197 gains/1 empty-case regression. Real vs10 no clear extra gain. Keep to remove fallback regressions, not claim primary speedup |
| s3_ragged12 | Round resident final runs to8 proposals and budget actual K8 capacity | Precision384;309:203 gains/2 Y128 regressions. Required UB enabler for256 batching |
| s3_lanes256_13 |256-ID vector batches, matching bitmap width/scratch, input reservation256 | Precision384; real vs12:2 primary stable gains/0 real regressions, W8 ~1.45/1.72ms.309:193 gains/15 regressions; reject global configuration |
| s3_prefetch14 | Two resident input slots; MTE2->V events3/4, existing output events1/2 | Precision384; real vs13:2 primary stable gains/0 regressions, W8 ~1.36/1.56ms |
| s3_partial15 | Consumer batches min(vector width, writer capacity); zero-count bypass | Precision384;309:217 gains/18 regressions. Not default |
| s3_o16_16 |16KiB output slots,256-ID prefetch and partial consumer | Precision384;309:229 gains/4 regressions, all Y128 padding/bandwidth cases. Instrumented60-check audit active |
| s3_w64_17 |64-ID scalar/input reservation,32KiB outputs | Precision384; full windows reveal stable regressions; not default |
| s3_w128_18 |128-ID reservation,16KiB outputs | Precision384; full windows active |
| s3_model19 | Existing O(W) count pass also gathers run/proposal counts; conservative full-output cost model requires10% predicted gain | Precision384; superseded by20's adaptive writer and int64 ceil correction |
| s3_adaptive20 |16KiB forY8/16,32KiB forY128, int64 count-derived run arithmetic; model19 | Precision384. Full309/real6 original-baseline windows active |
| s3_converge21 |Same model/pipeline,64-ID reservation, adaptive16/32KiB | Build/precision active; post-model tuning round1 |

A2 measured real profile for7: kernel3.13ms,40 blocks, scalar~40%,vector~46% (old7.81ms/~94%scalar). Simulator K513 single-group full-output check: duration90.36us/running83.14us; summed event durations68.08%scalar/23.24%vector include overlap and are not hardware utilization. First wrapper-based profiler attempts failed after environment re-sourcing; direct2 runner succeeds. Failed logs retained.

A5 isolated fresh package build and new-vendor launcher:287 pytest and384 complete-output cases pass on physical4. No A5 timing collected under another user's active combine benchmark. Source A2-only changes preserve the A5 architecture branch.

Local phase commits (not pushed):d963e0eac opt-in scalar experiments;0f46a2ade exact vector/stream implementation and documentation. Default vector/fast/prefetch controls are still disabled pending final acceptance. Original A5 PR untouched.

## Strict sanitizer audit correction

Old7 completed48 checks with exit0, but strict audit found10 initcheck failures. New16 instrumentation also reports an8-byte PRIVATE read at InitVectorOffsets despite exit0. vectorScratchOffset_ was not initialized when vectorOffsetsReady_ was false; compiler speculation exposes the private read. Initialize to-1 in Init and rerun instrumented checks. New batch append has removed old7 UB CausalRank errors in sampled16 logs, but no all-tools-pass claim is valid until strict raw-log audit passes.

## Post-model guard and safety work

- adaptive20 completed384 precision, original-baseline309-spec and real6 forward/reverse windows. Real6:6 stable gains/0 regressions, W8 approximately1.40/1.59ms. Guard309:212 gains/6 regressions. Reject as final: W16 count129 large-L regresses8–10%, one small-K and one count17 case5–7%.
- budget27 candidate reduces input reservation to128 forW16/32, keeps256 forW8, uses32KiB output forY128 orK<=128 and16KiB otherwise. These are internal resource choices; no shape legality restriction. Build and full-output gates active.
- init24 safety patch initializes cached scratch offset and masked Gather staging tails. Strict5-case initcheck:4pass, stream16 still PRIVATE1 reads when copying persistent LocalTensor scratch views. Not accepted.
- init26 reconstructs scratch view from its owning TBuf plus initialized integer offset; avoids the long-lived tensor metadata copy. Instrumented forced-vector/stream preflight active. No claim of sanitizer pass yet.
- release25 (offset/tail initialization, before26 view change) completed384+51 output checks; provisional only. Default controls remain opt-in.

## Large-batch/resource convergence work

- init26 forced-path5-case preflight strict audit:5/5 pass, each >=3 active clean launches, provenance and complete-output verification. Rebuilding scratch views removed PRIVATE1 stream reads. This is not yet an all-tools claim.
- budget27:384 precision; original baseline real6:6 gains/0 regressions.309-spec guard:210 gains/1 regression, Y128/W8/K128 large-L overlap7–13%. Not final default. Profile kernel1.648ms,40 AIV, scalar42.87%,vector58.96%,MTE2 14.63%,MTE3 4.15%,skew1.027. Ratios overlap.
- Runtime binary proof27: profiler-dumped aicore_binary.o exactly equals installed .o, SHA1df04eefc0fedeebafc0eb695bc076a218ac01d228c5e3108c5d833e132b68bb.
- stats30 defers run/proposal statistics until vector-eligible counts.384 precision;309-spec versus27:16 gains/0 regressions; real6 no>5% change. Keep provisionally.
- N512_29 failed correctness atK128 due fixed32-byte bitmaps aliasing. Discard binary. Bitmap stride now max(32,N/8), all three maps separately initialized.
- N512_31 (corrected bitmaps, W8 large batch):384 precision. Real primary2 both stable>5% gains versus27 (~1.1/1.27ms). Full309:7 gains/23 regressions versus27; Y128 loses residency and regresses2–3x. Reject unrestricted W8 adoption. Non-W8 kernel16 instruction SHA equals30; do not infer unrelated timing changes from instruction counts alone.
- model32 uses E rather than2E as non-table scalar lower bound to avoid overpredicting savings on repeated inputs.384 precision; original-baseline windows active. Intermediate only; still has unrestricted W8/N512 resource issue.
- split34 introduces internal key108 forW8/Y8; key8 keeps <=256 lanes forW8/Y16/128, keys16/32 keep <=256. Adaptive windows retain256 for non-Y8/W8 and128 for wider groups. Adds full two-input-slot budget gate for resident prefetch.384 precision; original-baseline309/real windows active.
- instrumented28 full60 checks active, forced-path all Y/W. Instrumented33 tool queue canceled before tool execution because the split architecture superseded it; compiled artifacts retained. Instrumented35 will run68 checks across all four internal keys, including new stream8/vector_y128 cases, after28 finishes. No pass asserted yet.
- convergence candidates36/37/38:priority input reservation256,128, and prefetch-disabled. Same split/model/guard semantics. Builds and384-output checks queued serially; complete A/B follows only after a final baseline clears original guards.

Scalar simulator/disassembly: unroll1/2/4 scalar events54449/48064/41996, summed scalar duration203.73/189.50/184.98us. All private-frame setups remain4720bytes; static direct-X29/X30 memory-op counts469/486/476. These static counts do not prove absence of dynamic spill. Simulator durations include overlap and are not hardware latency; complete-call A/B still rejects unconditional unroll4.

## Scalar fallback isolation and focused profiling

- strict28 audit completed60/60 clean checks (4 tools x15 shapes), >=3 active checked launches each, full outputs/provenance present. Includes allY/W and forced streams. Preserved all earlier failed logs.
- split34:384 precision and original-baseline309:170 gains/20 regressions. Real6:6 gains/0 regressions. Regressions mostlyW16 fallback; not accepted.
- Hardware guard profiling on the same physical3/1800MHz confirms kernel regressions, not merely host timing: tiny88.90→96.36us, count129Y128 tree371.78→397.98us, largeL/W16/K5132391.82→2596.22us.
- scalar39 compiles unaccepted W16/32 production paths without new vector/fast-table code; W8 tiny/Y128-smallK uses separate key208. Experimental PATH2 still enables vector paths for independent validation.384 precision. Guard kernels restore87.96/364.66/2338.00us. This demonstrates the benefit of compilation isolation; exact register/spill attribution is not asserted.
- scalar39 original309:82 gains/4 regressions. Three areW16/K128/overlap7–8%, oneW8/K17. Not final. wide40 restores32KiB output for wider groups;384 precision,309:77 gains/4 regressions, so writer size did not resolve those four. Reject as final baseline.
- fused45 restores combined count/cursor priming for scalar-only ALGO15 instances; avoids a new second metadata/cursor loop in unchanged fallbacks. Vector instances retain no-prime preprocessing. Build/precision/full original windows active.
- Prebuilt tuning36–38 and42–44 all384 precision; full A/B deferred because their baseline did not clear guards. They are not counted as convergence rounds.
- Instrumented35 forced-path68 checks active (all four keys, additional W8 stream/Y128). Instrumented41 queue canceled before tools because fused45 supersedes it; build artifact retained. Final production instrumentation will use the accepted scalar ordering and full76-check matrix including W8 large IDs/count129.

## Final guard isolation and convergence candidates

- fused45:384 precision; original309 A/B:84 gains/8 stable regressions, including W16/K512 overlap. Reject as final. Restoring fused scalar initialization alone did not recover all fallback behavior.
- frozen47: preserve exact6457722a1 scalar header under a separate namespace; key0 forW16/32, K<64 andY128/K<256, with original128-ID/32-row input and32KiB writer. New key108=W8/Y8 usesN512; key8 otherW8 usesN256. Input512, output16KiB with adaptive32KiB, prefetch enabled. Normalized key0 ISA exactly equals original5,158 instruction words, SHA17b38f0aacbdc26f545bc1895c6bcbf9aee74106fee129c8f50d47be853ecef3. Complete module SHA01bf6241ce9a5266c2342ad1d3a8755571beeddffb9a67afa2581df7166f37d9.384 precision+51 boundary full outputs pass. Original309 forward/reverse:77 stable gains/0 stable regressions. Real6 windows pending final comparison.
- frozen47 large execution:10,821,348,200 public output bytes; all2,705,337,050 int32 compared. Nonzero mask byte offset8,589,969,916, proving execution beyond2^31 elements and bytes. Physical5;3.73s includes complete host comparison, not a latency benchmark.
- frozen47 hardware profile: realK513,40 AIV,1800MHz, kernel1.2528ms; mean scalar38.47%,vector58.91%,MTE2 12.44%,MTE3 5.51%; per-core1209.61..1251.45us,skew1.0346. Ratios overlap and are from independent metric launches. Exact runtime binary comparison still to be recorded.
- forced35 strict audit completed68/68 clean checks; production46 completed76/76. Each audited launch has full precision/provenance and >=3 active clean checks; old exit0-with-errors records remain preserved. Frozen production48 full76 still active.
- tuning49/50/51 are based on frozen47: input256, input128, and prefetch-disabled respectively. All384 precision pass. Full309+real6 forward/reverse A/B against latest accepted candidate now queued; these are the actual convergence rounds. Earlier tuning36-38/42-44 only had precision and do not count.
- Commit68283569d records safety corrections and frozen fallback, controls still opt-in. No push or A5 PR modification.

## Final implementation and completed evidence

Final implementation commit fb8223a5f, branch perf/union-sparse-meta-a2-vector-20261102. Production kernel/tiling source exactly restores accepted47fecd205 after rejecting c3227d9ee. Earlier pending/active entries above are chronological observations, superseded by the completed records here. No push, no A5 PR mutation.

All following complete A/B rounds use the same 309-spec guard and real6 inputs, warmup5/repeat50/3 groups, forward/reverse windows, complete three-int32-output comparison including padding. Shapes include all Y/W, sparse counts, K boundaries, large B/L, low groups and distribution holdouts. Exact sources/config/install/SHA and raw JSON reside in results/<tag>; comparison files name the baseline. Gain requires >5% in both windows including group envelopes; candidate dispatch requires model margin10%.

| Tag | Base / exact candidate intent | Precision | 309 gains/regressions | real6 gains/regressions | Profile / decision |
|---|---|---|---|---|---|
| s9_frozen47 | 6457722a1; preserve old key0 ISA and UB, W8/Y8 N512, otherW8 N256, resident prefetch | 384+51 full outputs | 77/0 | 2/0 | realK513 scalar38.47%, vector58.91%,1.2528ms; accepted |
| s10_w256_49 | 47; input window256 | 384 | 0/0 | 0/0 | no retained gain, discard |
| s10_w128_50 | 47; input window128 | 384 | 1/0 | 0/0 | sole gain is unchanged W16 key0; no changed-path benefit, discard |
| s10_noprefetch51 | 47; global prefetch off | 384 | 6/3 | 0/0 | Y8/K513 guard regresses; discard |
| s11_mixed52 | 47; prefetch off only Y16/128 | 384 | 18/1 | invalid/interrupted | Y16/K513 disjoint regresses7.7%; discard |
| s12_w256_53 | unaccepted52; input256 | 384 | 14/0 | 0/0 | no changed-path qualified gain; not a final47 convergence round |
| s12_w128_54 | unaccepted52; input128 | 384 | 0/14 | 0/0 | discard |
| s12_out32_55 | unaccepted52; output32KiB | 384 | 0/63 | 0/2 | discard |
| s12_w64_57 | unaccepted52; input64 | 384 | not run | not run | correctness only; no convergence claim |
| s13_scoped58 | 47; separate key128/Y128 without prefetch, preserve8/108 prefetch | 384 | 0/5 | 0/0 | unchanged ISA did not guarantee whole-call timing, discard |
| s14_w256_59 / w128_60 / out32_61 | unaccepted58; window/output tuning | 384 each | not run | not run | gate stopped because58 failed; no A/B claim |
| s15_w64_63 | restored47; input64 | 384 | 0/43 | 0/2 | realW8 ratios0.161/0.161 K512 and0.179/0.179 K513 relative original, slower than47; discard |

49/50/51 constitute three consecutive complete A/B rounds without retainable gain after47. The narrower52/58 and later63 also failed guards. No unaccepted baseline was promoted. Do not infer kernel cause from equal ISA or count apparent unchanged-path gains as optimization evidence.

Safety completed: forced28 strict60/60, forced35 strict68/68, production48 strict76/76 (four tools x19 shapes), all requiring >=3 actually checked clean launches, full outputs, correct vendor/binary, no ignored launches and no tool error. Candidate56 strict76/76 and62 strict8/8 belong to rejected variants; they do not replace production48. All historical failing tool logs remain. Tool exit0 alone is not accepted.

Final clean package release_fb8223a5f and fresh wheel: pytest287; precision384; boundary51; formal ACLNN PASS. Scalar/fallback huge output10,821,348,200bytes: every2,705,337,050int32 compared, nonzero mask at byte8,589,969,916. Vector huge output2,420,703,232bytes: every605,175,808int32 compared, W8/H128/Q1024/K513, all padding. A5 fresh final source287pytest+384precision PASS, original interface wheel bridge and unique finalvendor. A5 npu-smi snapshot timeout retained as operational gap; no A5 performance claim. Final A3 ascend910_93 target compile PASS; no A3 hardware claim.

Final actual kernel SHA01bf6241ce9a5266c2342ad1d3a8755571beeddffb9a67afa2581df7166f37d9, tiling266bb85eb6ea54f618801cb5b15b9bcb6a2e04fa2d26a8ff52af87a3a5ea618b. Actual msprof dumped final .o matches installed .o exactly. .run7d2238471129e96fcf34d70e9b342578d2d91be772ffb9a4757a4e8cb5f4a608, wheel a0e8ea3fa1eedbe9dc253632cf303d94d4754fe649f88470bf7fe658c9d9b0eb. Final47/cleanfb entire kernel matches; exactkey0 normalized5,158-word ISA matches original.

Final fresh real6:2 gains/0 regressions. W8K512 original7532.09/7578.02us ->1097.14/1092.95us (6.87/6.93x); K5137710.89/7722.05 ->1249.54/1247.41us(6.17/6.19x). W16/32 unchanged. Same151,003,136outputbytes; E7337984/7354368; actualunion1555539/1557587; padding62.913/62.864%.

Final fresh hardware profile physical4/1800MHz/40AIV:1251.540us; scalar38.476%,vector58.876%,MTE2 12.458%,MTE3 5.466%; core1208.83..1253.71us skew1.0371. Memory independent launch GMread49053KB,GMwrite149530KB,GM->UB30900KB,UB->GM153207.5KB. Overlapping metrics are not additive. Remaining vector/control/output costs justify retaining calibrated dispatch; no evidence for new load balancing or claiming HBM saturation.

Fresh final first309 window:76 gains/2 stable regressions, Y8/K513 empty W8 andW32. Preserved original failed comparison. Focused same-shape W8/16/32 forward/reverse full-output whole-call audit:0stable regressions. Additional hardware BasicInfo50launches in each order: emptyW8 original13.22/13.16us ->final13.80/13.69us (+4.39/+4.03%); emptyW32 original17.920/17.880 ->17.910/17.970us (-0.056/+0.503%). This overturns the stronger single-launch inference (11.96->14.42us) but does not delete it. Full309 independent repeat is recorded separately when complete; no blanket zero-regression claim based only on a focused pass.

Simulator47Q8 andQ512 complete native full-output checks. Q512 summed scalar trace95.31% is an event-duration statistic across cores/initialization, not the hardware38.48% pipe ratio. Q4096 timeout300s partial trace remains, not a pass. Complete original traces archived remotely raw_simulator_traces.tgz SHA116e91ccd7151640efed187e3f6e387ceab60e856d64305871dc7cb83ed9cd0e; CPU simulation wall time is not NPU latency. Source-line attribution not established from release trace.

Invalid windows: own52/other-window overlap and57 precision overlap invalidate affected52perf; files moved/flagged in invalid_overlap_52 and perf_overlap*_invalidated.json. First58 inherited lock deadlock occurred before device work; invalid_deadlock58 preserved, retry clean. Unified per-card lock now covers every Python/device call, correctly reuses inheritedFD3/9. No other user's jobs stopped.

No GBSA end-to-end TPS/Wall result, no A3 hardware acceptance, no A5 latency comparison. Dynamic-U/packed-mask/fused-consumer interfaces not changed. Reproduction and final evidence index accompany docs/a2_optimization_results_20261102.md.
Final independent full309 repeat on physical1:79 stable gains / 0 stable regressions. Exact same immutable releasefb via install symlink; four fresh processes/windows. Initial2 empty anomalies remain preserved; focused same-shape0reg and50-kernel sampling below5% support non-reproduction, not a precise allocator/host diagnosis. Final report records both windows and small-shape variability.
