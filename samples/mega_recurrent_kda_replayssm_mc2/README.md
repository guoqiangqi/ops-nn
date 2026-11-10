# TP8/B8 ReplaySSM M64/B1 + CCU-MS

This version restores the original producer's projection schedule and buffers
while retaining the M64/B1 CCU pipeline. It supports Ascend 950, DSL 0.8.0 Native,
32 AIC / 64 AIV, exactly TP8 with per-rank B8 (gathered B64), S8/N12/H7168/D128.
Each rank contributes the complete 7,340,032-byte BF16 RS input and receives
917,504 bytes. Other TP/batch values fail explicitly.

## Invocation

```python
from ops.mega_recurrent_kda_replayssm_mc2 import mega_recurrent_kda_replayssm_mc2

output = mega_recurrent_kda_replayssm_mc2(
    *original_18_tensors, scale, lower_bound, rms_norm_eps, group=rs_group,
)
```

The original 18 tensors and three scalars retain their order and mathematics.
The caller supplies its full eight-rank CCU-MS group. Input is `[64,8,7168]`;
the BF16 output is `[8,8,7168]`, already reduced/scattered. Replace computation
and its trailing RS together; Commit and AllGather remain in the caller.
Conv/replay buffers update in place, checkpoint stays read-only, and six
projection weights retain their original NZ storage.

Internally, OProj writes chunk-major communication input directly. B1 request
ordering, eight publication/data chunks, ready/done flags and stream joins remain
necessary for overlap. The restored main-to-auxiliary projection barrier is
cube-only, as in the original producer. This is a combined producer restoration;
the measured change is not attributed to any single edit.
Each measured invocation has one MIX compute Task and ten CCU Tasks (ready,
eight data, finish), without an additional standalone AIV network or D2D packing
Task. CCU activity and computation can still contend for memory bandwidth.

The operator owns its cached plan and buffers. The framework owns group lifetime,
warmup and graph capture/release. Warm resources eagerly before capture. Reuse
stable hidden/checkpoint storage, readonly layer roots and the same binding;
serialize calls sharing its output/workspaces. Cache clearing is optional teardown
after retiring graphs, not part of the mathematical call.

Before group initialization configure `HCCL_OP_EXPANSION_MODE=CCU_MS`,
`HCCL_USE_NEW_SELECTOR=1`, the matching strict `HCCL_TUNER_PLUGIN` and
`CANNBOTDSL_NATIVE_BINARY_MODE=require`. The tuner rejects non-MS candidates;
verify actual CCU-MS engine selection on every participating rank.

## Build and checks

```sh
python net/native_package/build.py --operator mega_recurrent_kda_replayssm_mc2 --target dav-3510
# MC2 pytest modules skip by default on build hosts, before importing runtimes.
python -m pytest test/mega_recurrent_kda_replayssm_mc2
# Explicitly enable the CPU/source contract tests when wanted:
python -m pytest test/mega_recurrent_kda_replayssm_mc2 --run-mc2
```

The opt-in group builds the restored B8 Native entry and pure reference together
with matching Python sources, CCU library, tuner and integrity metadata. Use the
matching configured Toolkit (`MC2_CANN_ROOT` or its environment); rebuild instead
of combining the restored source with an older wheel. CPU mocks check interface
and mutation contracts, not NPU math or performance. NPU programs must run through
the site's scheduler; on 10239 use qrun-next, with Toolkit setup, repo/install
PYTHONPATH and `TORCH_DEVICE_BACKEND_AUTOLOAD=0` in the submitting shell. Do not
override scheduler device allocation.

## Measurement and limits (2026-11-06)

Job `28299a899ac84675` completed with exit 0 on all eight allocated cards. All
three paths passed original-golden math/state, checkpoint/readonly/unused Conv,
physical NZ, eager/npugraph_ex and three NaN replay checks. Every rank's actual
CCU-MS engine, complete Task sets and positive CCU Loops were checked.

The graph contains ten consecutive calls with ten independent mutable states,
five warm graph replays and no reset/copy/barrier between measured calls. The
following business Task spans take max across eight ranks for each call, then
the median of fixed calls 1..9. All ten calls remain in the complete graph result.

| Path | Continuous-call Task span (us) | Complete ten-call graph (us) |
|---|---:|---:|
| Original pure + recipe whole CCU-MS RS | 281.792 | 2989.0685625 |
| Restored producer + same-granularity serial CCU | 352.254 | 3950.663 |
| Restored producer + overlapped CCU | 264.325 | 3028.295 |

The steady overlap observation is 17.467 us (6.20%) below the original path.
However, its complete ten-call graph is 1.31% slower. This release does not claim
stable or complete-graph speedup. In the respective limiting ranks, the first
call is 646.716 us for overlap and 444.36015625 us for the original path; overlap's
nine inter-call gaps total only 1.512 us and its final completion tail is 0.579 us.
The first-call excess is retained and its cause remains unproven.

The native whole-HCOM median is 38.120 us, consistent with the earlier roughly
37 us continuous RS observation. It is an independent component median: do not
add it to compute medians, treat it as isolated-call latency, or substitute it
for a different run's full HCOM. Independent single-call graphs have different
arrival/completion waits and are kept separate. This B64 case also differs from
the user's original total-B8 probe, whose RS selected AIV.

The measured restored source SHA256 is
`fabeec4d9ee870c4c6d2a8b9be150356e7ce15fb16a1fd464ed9a52129063f0a`.
That hardware run used an explicitly loaded Native compiled from this exact
source; it does not by itself certify a separately rebuilt installed wheel.
Source selector validation flags remain conservative rather than promising
hardware acceptance on another installation. Raw profiles and validation receipts
are retained outside this source repository. M128/B2 is not part of this release.
