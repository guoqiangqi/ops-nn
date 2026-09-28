# Bounded M1 stage-event experiment

**Conclusion:** this explicit dependency model does not reproduce a substantial N64 advantage using the existing constants. It does explain why charging independent startup at every N boundary strongly biases the old score against N64, and why caching one additional half stage need not improve the critical AIV. It is not accurate enough to select a production tiling.

Run `python3 model.py` in this directory. It reads the existing18 candidate rows and their actual `cores` SWAT tile lists, performs no search, modifies no repository file and performs no NPU action. Runtime is approximately1 second. `ranking.csv` and `results.json` contain every score, resource service count and sensitivity case; `events_C02.csv`, `events_C10.csv`, `events_C14.csv` retain complete event timelines for N64/N128/N256.

## Dependency graph

Every event follows `end = max(resource_available, dependency_1, ..., dependency_n) + service`. DMA completion adds400/800 cycles after transfer service; its engine can issue another transfer without waiting that full completion latency. These values are existing solver estimates, not measured instruction latencies.

Each actual SWAT core has two persistent AIV streams and one AIC stream. Ordered actual `(M,N)` extents are taken from `cores`, including N256's split final N128 task. Cores with identical extent sequences reuse an identical simulation, rather than substituting aggregate maximum-N/tile counts.

AIV stage dependencies:

1. Acquire the actual L1 ring slot, released by AIC's last MTE1 read of its prior owner.
2. Account for existing169 stage issue cycles (167 short,21 empty).
3. Acquire packed UB input slot, released when its previous VF completes.
4. Copy the actual packed K slice using its cache hint, `slice_start_K < cacheK`. MTE2 service is32 DMA-start cycles plus `max(bytes/32, bytes/(HBM_or_L2_rate/(2*cores)))`; completion latency is800 cold or400 warm.
5. VF requires completed MTE2 and an output UB slot released by its previous MTE3. VF service is expanded elements/96.
6. MTE3 reads the converted output, service expanded bytes/128. The stage is ready only after **both AIVs** finish their own slices, followed by the existing16-cycle protocol floor.

AIC stage dependencies:

1. Copy A into its L1 ring slot before the B-ready wait. At each scale window start, copy actual remaining scaleA/scaleB through the separate AIC MTE2 pipeline into alternating scale slots. Scale slots release after their last MTE1 read. These are explicit dependencies, not a per-N fixed penalty.
2. Generic A/B/scale L1→L0 service waits for A, scale, converted B and the selected L0 ping-pong slot. The slot releases on MMAD completion. Four operand descriptors plus one MMAD issue each use114/5 cycles, preserving the prior generic114 estimate.
3. Model the actual N256/KL256/BK128 split path: A/scaleA prefeed before B readiness, two separately locked N128 B fragments,8 rather than10 descriptors, and A's slot live through both MMADs. Model legal K256 merge as well. Mode changes fence previous aliasing A/B consumers as `SwitchSplitNL0Mode` does.
4. Cube service is32 launch cycles plus padded MACs/8192. Final MTE1 releases the producer's L1 credit before the final MMAD necessarily finishes.
5. After each N task, Fixpipe waits for its final Cube result, then costs32 descriptor cycles plus padded internal output bytes/128. Its completion blocks the next use of that L0C accumulator, but does not block independent AIV work for the next N task.

There is **no1536-cycle N penalty and no extra48-cycle stage sum**. The16-cycle protocol edge, actual descriptor work and credit waits explicitly replace the latter approximation. All rings persist across N; only actual scale-window and accumulator dependencies restart.

## Main comparisons

C14 is the original N256, C10 is N128/KL512 and C02 is N64/KL1024. All three use4/4 rings and the original candidate's cache prefix. These are model units, not device microseconds.

| Assumption | N256 C14 | N128 C10 | N64 C02 |
|---|---:|---:|---:|
| PR, recorded cache policy | 110066.6 | 110782.9 | 116249.9 |
| DT bandwidth, same recorded candidates/policies | 80996.3 | 79791.8 | 81208.1 |
| PR, remove completion latency | 104515.6 | 104211.6 | 109133.9 |
| PR, infinite B-side UB/L1 credits | 105012.4 | 105011.6 | 109933.9 |
| PR, insert full barrier at each N | 114465.0 | 122055.8 | 146441.9 |
| PR, two L0C accumulators | 110066.6 | 110782.9 | 116249.9 |
| PR, all B requests cold | 139762.5 | 139348.6 | 139365.6 |
| PR, common cacheK3072 | 114633.2 | 115688.2 | 116249.9 |
| PR, common cacheK3584 | 110066.6 | 110782.9 | 116249.9 |

The common-prefix experiments are restricted to these three candidates, for which those thresholds are exact DMA boundaries. The DT experiment changes bandwidth only; it does not regenerate DT cache policies or claim that the18 PR tilings would be DT AUTO choices. Infinite B credits removes only packed/converted UB and converted-B L1 reuse constraints, leaving A/scale/L0 capacities intact.

N64 is5.62% slower than N256 under the recorded PR policies; with all B cold, it is only0.28% faster. No tested physically interpretable dependency change recovers the measured approximately8% single-input advantage. Thus the result does **not** establish that the current N64 device gain is caused by the modeled credits alone.

## What the bulk maximum misses

- **Credit feedback is stage-local.** Increasing L1/UB depth can prevent a specific later VF/DMA from stalling, even when aggregate engine workloads and global bytes are unchanged. Here removing B-side credit limits saves N256 about5054 cycles and N64 about6316;2-buffer candidates incur much larger stalls. Summing work divided by buffer count does not reproduce these recurrences.
- **B-ready joins two AIVs.** C02 has54 warm and72 cold slice requests on each AIV. Extending prefix3072→3584 changes AIV0 to72 warm/54 cold, while AIV1 remains54 warm/72 cold. `max(AIV0_ready,AIV1_ready)` remains on AIV1 and the score stays116249.9. The prior aggregate-byte score predicted an improvement of5943.7 cycles for that same change. This is a concrete missing critical-producer dependency, consistent with the parent device observation that the extra cached half stage did not help.
- **N boundaries do not empty the B producer.** Inserting an artificial full N barrier increases N64 by30192 cycles but N256 by4398.4. Therefore a startup term summed across N imposes a strongly asymmetric error, even without any changed bandwidth constant.
- **Final MTE1, not final Cube/Fixpipe, returns converted-B credits.** Holding a slot through MMAD or output would invent extra stalls. The model explicitly returns it at the last read.
- **L0C DB is conditional on actual overlap.** Here the next N's producer/operand dependencies finish after prior Fixpipe already drains, so a second accumulator has no effect. This is a model prediction only; measured Fixpipe/scalar overhead beyond the modeled payload could reverse it.

Resource busy times and wait counters in `results.json` are diagnostics. Wait counters overlap each other and across AIVs; they must not be added together as a latency decomposition.

## Limits that prevent production use

1. The engine clocks and issue/completion estimates are inherited host-model constants. In particular169 AIV issue cycles are assigned at stage issue as a lump; the actual scalar program's wait/issue positions are not reconstructed instruction by instruction.
2. HBM/L2 use fixed equal shares across active AIVs, with local-engine transfer service serialized. This is not a global request queue, does not model changing active-core counts, interleaved hit/miss completion, memory-channel partitioning or request reordering. AIC scale/A transfers are separately bounded using per-core shares; simultaneous contention with B is not globally arbitrated.
3. `cacheK` is assumed to identify actual warm hits throughout the run. Real cache capacity, replacement, partial eviction by six other resident inputs, and overlap with scale/output traffic are absent. The model therefore ranks large-prefix C15–C17 very favorably without proving that those hits can persist in the measured context.
4. Fixpipe uses the existing padded payload rate and one32-cycle descriptor. It omits unmeasured scalar/layout/dispatch costs; no unexplained1536 constant was substituted. This may substantially understate short-task per-N overhead.
5. Pipe events are treated as enqueueable without globally blocking the scalar stream except for cross-core FREE/READY ordering. Actual implementation/compiler wait behavior could add dependencies; conversely the fixed transfer-service sharing could overstate them.
6. The simulator checks actual resource recurrences and conserves packed B payload, but has not been validated against a hardware instruction trace. It cannot establish the absolute score or the full candidate ranking as measured performance.

Recommended use: preserve the artifacts as a bounded explanation of missing dependencies. Do not merge an event-score solver or force N64 based on this experiment. The direct normal-API repetitions and controlled residency tests remain decisive for the current task.

## Complete18-candidate PR order

| Rank | Candidate | BN/BK/KL/SK | L1/UB | cacheK | Score |
|---|---|---|---|---|---:|
| 1 | C17 | 256/128/256/7168 | 4/4 | 5376 | 93326.8 |
| 2 | C16 | 256/128/256/7168 | 4/4 | 5120 | 95779.5 |
| 3 | C15 | 256/128/256/7168 | 4/4 | 4352 | 102798.7 |
| 4 | C14 | 256/128/256/7168 | 4/4 | 3584 | 110066.6 |
| 5 | C10 | 128/256/512/7168 | 4/4 | 3584 | 110782.9 |
| 6 | C02 | 64/512/1024/7168 | 4/4 | 3072 | 116249.9 |
| 7 | C05 | 96/320/640/7680 | 4/4 | 3200 | 116712.3 |
| 8 | C08 | 128/256/256/7168 | 4/4 | 3584 | 126026.3 |
| 9 | C00 | 64/512/512/7168 | 4/4 | 3584 | 127077.2 |
| 10 | C13 | 192/128/768/7680 | 2/2 | 3072 | 146590.9 |
| 11 | C12 | 128/256/768/7680 | 2/2 | 3072 | 160323.7 |
| 12 | C04 | 64/512/1536/7680 | 2/2 | 3072 | 163391.1 |
| 13 | C11 | 128/256/512/7168 | 2/2 | 3584 | 167970.7 |
| 14 | C03 | 64/512/1024/7168 | 2/2 | 3072 | 170793.0 |
| 15 | C07 | 96/320/960/7680 | 2/2 | 2880 | 172915.3 |
| 16 | C06 | 96/320/640/7680 | 2/2 | 3200 | 179906.3 |
| 17 | C09 | 128/256/256/7168 | 2/2 | 3584 | 220921.2 |
| 18 | C01 | 64/512/512/7168 | 2/2 | 3584 | 228936.3 |

## Source anchors

- `/home/s00940320/ops-tensor/include/blaze/gemm/kernel/kernel_matmul_mix_weight_prologue.h:73`: stage iteration with persistent L1 ring; `:254`: actual two-AIV NZ K slices; `:290`: acquire L1 FREE before conversion; `:321`: persistent UB indices and input/output slot lifetimes; `:375`: per-slice cache-hint predicate.
- `/home/s00940320/ops-tensor/include/blaze/gemm/block/block_mmad_weight_prologue_mx.h:280`: scale-window and A copies; `:381`: split/generic L0 alias fence; `:398`: Nsplit A prefeed and two B consumers; `:620`: generic operand/L0 locks; `:727`: per-N Fixpipe; `:735`: stage release and scale-slot advance.
- `/home/s00940320/ops-nn/matmul/quant_batch_matmul_v4/op_host/op_tiling/arch35/quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.cpp:50`: inherited throughput, completion, descriptor and issue constants. These constants are model assumptions in that source, not official measured ISA timings.
