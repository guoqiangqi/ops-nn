# M1 persistent-stream CPU prototype

## Outcome

No production file or NPU action was used. Both the PR and DT CPU profiles retain MAIN01's original `BM16/BN256/BK128/KL256/SK7168/L1=4/UB=4` tiling. The requested startup and resource changes do **not** independently justify selecting N64. No constants were retuned to select it.

The recommended **research** scope is `M == 1 && NZ && !bias && !InputsFitL2()`. This protects the existing resident EX01/02/03 solutions and is a resource condition, not a shape list. Even this scope is an unvalidated model experiment, not a demonstrated performance improvement.

Files:

- `baseline/probe`: current production v4 solver/header rebuilt using the frozen R7 probe/dependencies.
- `candidate/probe`: changes applied to all M1/NZ/noBias shapes.
- `streaming/probe`: additionally requires inputs not to fit L2.
- `m1_nonresident_stream_model.patch`: complete solver/header patch for that restricted version; `git apply --check` passed against the current production repository.
- `halfstage/probe` and `halfstage_only.patch`: separate cache-alignment experiment on top of `streaming`; **not part of the main prototype**.
- `diagnostic/probe`, `diagnostic/PR32_auto_trace.log`, `candidate_ranking.json`: full evaluated resource scores and best evaluated solution per N. Paired four-UB scores are also traced only when the resource solver declares them legal.
- `manifest.json`: source commit/hash, rebuilt binary hashes, profile parameters and validation scope.
- `build.py`, `variants.py`, `halfstage.py`, `run.py`, `run_streaming.py`, `run_halfstage.py`, `trace_search.py`: reproducible build/run entry points. `build.py` explicitly reads the current production solver/header; retained snapshots preserve this experiment's inputs.

## Model change

Production currently multiplies the startup vector slice by `maxWeightN`, which sums all N tasks on the critical core. Its first L0 payload is likewise summed, and all N transition/Fixpipe work is placed outside the steady-state maximum.

The prototype tracks `maxSingleWeightN`, the largest actual completed SWAT fragment, including merged/split tails. This is a conservative single-slice bound; it is not a sum of different N tasks. For the scoped shapes:

```
startup = max(one_slice_MTE2 + one_slice_VF + one_slice_MTE3,
              first_A_and_scale_bytes / AIC_MTE2_rate)
          + one_fragment_first_L0_service

boundary = total_local_Fixpipe_service
         + all_actual_scale_bytes / AIC_MTE2_rate
         + tile_count * (existing_N_transition_proxy + scale_windows * 2 * DMA_start)

consumer = max(Cube_service, AIC_feed_service) + boundary
score = max(consumer, B_producer/GM/credit_bounds) + startup + exposed_KL_handoffs
```

`N_transition_proxy=1536`, KL transition 48, protocol floor 16 and all bandwidth/issue constants are unchanged. The scale payload is not added to GM traffic again; it constrains the separate AIC MTE2 pipeline. The aggregate memory service expression itself is unchanged.

This relocation reflects the persistent AIV rings: AIV can convert the next N task while AIC handles scale/L0C/Fixpipe for the previous task. It conservatively keeps those boundary services serial within the consumer. The 1536-cycle transition remains an empirical proxy; its correct exposed cost is **not established** by this experiment. Startup plus full steady service is also an upper estimate, not a cycle-accurate schedule.

The existing finite N candidates remain unchanged. Only their `seed waves + 1` rejection is removed for scoped M1 cases: more N tasks need not increase total K-stage handoffs. Capacity, UB/L1 feasibility, payload lower bounds, cache-bypass preservation, K64 guard and the existing candidate comparator remain in effect. No exhaustive grid or new shape constants are introduced.

## Automatic solutions

Notation is `BM, BN, BK, KL, scaleKL; L1/UB`. Model scores are float ranking units, **not measured device latency**.

| Case | Restricted automatic solution, PR and DT | PR baseline → prototype | DT baseline → prototype |
|---|---|---:|---:|
| MAIN01 | 16,256,128,256,7168; 4/4 | 119277.320 → 106611.656 | 83299.250 → 75784.133 |
| EX01 | 16,512,64,128,512; 4/4 | 10426.917 → unchanged | 10426.917 → unchanged |
| EX02 | 16,32,1024,1024,6144; 4/4 | 4529.667 → unchanged | 4529.667 → unchanged |
| EX03 | 16,48,640,640,6400; 4/4 | 5514.000 → unchanged | 5514.000 → unchanged |

The unrestricted all-M1 prototype changes EX01/02/03, G15 and G17 from 4/4 to 2/2 without changing their geometry. Their new dominant service bound hides the additional credit advantage, creating a score tie whose earlier 2/2 resource is retained. These ring changes have **not** been measured. This is the concrete reason to retain the narrower nonresident scope when protecting the existing small cases.

## MAIN01 ranking and why N64 does not win

PR best evaluated resource solutions by N (4/4 ties with 2/4 on these service-limited cases; the solver ultimately prefers 4/4):

| Rank | BN/BK/KL/scaleKL | Memory | AIC feed + boundary | Startup | Exposed handoff | Score |
|---|---|---:|---:|---:|---:|---:|
| 1 | 256/128/256/7168 | 100490.070 | 59349.797 + 10312.750 | 1249.583 | 4872 | 106611.656 |
| 2 | 128/256/512/7168 | 100337.750 | 66303.000 + 16719.750 | 1257.833 | 6048 | 107643.586 |
| 3 | 192/128/384/7296 | 101373.031 | 74472.000 + 11914.500 | 1355.250 | 5472 | 108200.281 |

The best evaluated N64 solution is BK448/KL896/SK7168, score113772.539. The requested N64/BK512/KL1024/SK7168/4/4 manual candidate scores114889.531 on PR and108945.836 on DT. It is legal, covers the matrix exactly and has identical host/kernel scheduler coverage. Its PR decomposition is:

```
Cube 24192; AIV 64512; AIC feed 70488; AIC boundary 31135.5;
memory 107567.195; depth 69248.516; startup 1274.333; KL handoff 6048.
```

Compared with N256, N64 has the same 32768 expanded elements per AIV stage and the same 1152 accumulated N per most-loaded core. Its startup therefore becomes almost equal instead of approximately four times larger. But it has 18 rather than 5 N boundaries, loses the N256/KL256 prefeed path's handoff reduction, and the existing KL-aligned cache policy falls from3584 to3072. Those remaining model terms explain why it still loses. On the DT profile the AIC consumer dominates, so the model is even less favorable to this narrow tile. Device evidence is required before reducing the remaining boundary or exposed-handoff estimates.

## Independent half-stage cache experiment

A legal NZ cache boundary belongs to `{q*KL, q*KL+kUB}`. It is **not** generally a multiple of kUB: e.g. KL192/kUB128 has unequal128/64 slices. The new diagnostic chooses the largest of the two boundaries within the unchanged half-L2 byte budget. Only scoped M1 nonresident shapes use it.

For MAIN01 N64/KL1024/kUB512,3584 is the exact border between `[3072,3584)` and `[3584,4096)`. The kernel's actual GM slice and NZ copy use those K extents. A shortened final tail cannot cross an earlier exact slice boundary. This establishes logical DMA boundary safety, not finer cache-line residency or a performance benefit.

PR N64's cache prefix becomes3584; score114889.531 →108945.836. It still loses N256 because AIC feed+boundary101623.5 now dominates the reduced memory term. N96/KL640's prefix3200→3520 improves its score114155.016→110052.398, also insufficient. All automatic583 and38 tilings remain unchanged on both CPU profiles.

Parent's independent normal-API device experiment reports N64 prefix3584 slower than3072 in that run. Therefore the legal half-stage policy must **not** be merged on the strength of this aggregate-byte model. An additional half-stage keeps one AIV's cold slice count unchanged, while readiness requires both AIVs; summing cached bytes alone does not represent that critical producer. The current model also lacks residency context from unrelated simultaneously resident inputs. These are unresolved modeling limits.

## Exact validation

Each baseline/candidate run uses32 AIC, UB253952, L1524288, L0A/B65536, L0C262144; core/vector1.65GHz. PR uses HBM992,L23200 bytes/cycle,L2 capacity134217728. DT uses HBM2240,L23200,L2 capacity117440512. These are CPU model inputs, not new hardware measurements.

- All583 rows valid, exact coverage and AIC/AIV scheduler equality on both profiles, for baseline/all-M1/restricted/half-stage variants.
- The576 spreadsheet cases plus6 non-M1 main/special cases: all582 rows have identical complete30-word tiling **and identical score JSON** versus v4, on both profiles and all variants.
- Original38: all31 non-M1 rows likewise identical. The restricted and half-stage variants preserve all38 complete tilings, including all seven M1 rows.
- Complete canonical non-M1 tiling dictionaries are emitted in paired `*_nonm1_baseline.json` and `*_nonm1_candidate.json` files; SHA256s are recorded in the summary files. `streaming_summary.json`, `halfstage_summary.json` contain explicit empty changed-tag lists for both full suites/profiles.
- No NPU test, package installation, production-source modification, performance claim, or automatic promotion was performed.
