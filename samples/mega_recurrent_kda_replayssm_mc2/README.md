# TP8 ReplaySSM M64/B1 + CCU (validation pending)

This experimental operator derives its recurrence from the ReplaySSM on master
`3e5cf5b2cf3e90cb448299259f746d12e866bf14`, including PR!11's FP32 FMA changes.
The existing pure ReplaySSM operator is unchanged.

## Scope

- Ascend 950, 32 AIC / 64 AIV, CANNBotDSL 0.8.0 Native contracts.
- TP8 only; per-rank batch 4 or 8, gathered batch 32 or 64.
- S=8, N=12, H=7168, D=128. Other TP/batch values raise.
- M64/B1 production, four/eight rounds, each round publishes one B1 slice
  for each of eight destinations. OProj writes the chunk-major RS input.
- CCU-MS performs the complete eight-rank ReduceScatter. No missing-rank proxy.
- Commit and AllGather remain caller responsibilities. Replace Mega + RS
  together; do not apply another RS to this operator's output.

This is a draft for review, not an accepted performance release. The latest
compute providers have compiled and installed in an isolated ARM environment.
A compute-only probe on 10090 has verified complete output/state bitwise equivalence
with the latest pure operator for one saved TP8/B4 rank0 fixture, unchanged
checkpoint/Conv slot0, three poisoned eager repeats and three NPUGraph replays.
Repository-fixture validation now passes: upstream TP8/B8 and the TP8/B4
extension each passed two repetitions of the pinned repository precision test,
including exact checkpoint and untouched Conv-slot checks. On the repository
B4 fixture, the separate M64/B1 compute probe passes every output/state field,
matches latest pure bitwise, and passes three poisoned eager and graph replays.
Maximum absolute errors are 7.6294e-6 for output and 3.8147e-6 for replay U.
The earlier model-diagnostic fixture is a separate dataset (hidden std about
1.0 versus 0.02 in the repository generator); it still has one Conv mismatch
and three replay-decay mismatches shared by pure/probe. Those results remain
preserved and do not describe a failure of the repository fixture test.
B4 is an extended test case, absent from the original batch parametrization.
Communication/all-rank/npugraph_ex validation and hardware Task performance remain
pending. Historical results do not constitute acceptance of this revision.

## Interface

```python
from ops.mega_recurrent_kda_replayssm_mc2 import (
    mega_recurrent_kda_replayssm_mc2,
    clear_mega_recurrent_kda_replayssm_mc2_cache,
)

# Same 18 tensor arguments and three scalars as pure ReplaySSM.
# rs_group is an existing, warmed-up, eight-rank CCU-MS group.
output = mega_recurrent_kda_replayssm_mc2(
    *tensors, 128**-0.5, -5.0, 1e-5, group=rs_group,
)
```

The output is BF16 `[per_rank_batch, 8, 7168]`. Checkpoint is read-only;
Conv/replay buffers update in place. Prepare six NZ projection weights and
the Conv packing exactly as required by the original ReplaySSM API.
Keep allocations, group identity and invocation order stable. All ranks warm
the same shapes before graph capture. Release graphs before calling
`clear_mega_recurrent_kda_replayssm_mc2_cache(rs_group)`, then destroy the group.

The source retains internal historical schedule classes; only the B4/B8
entries selected by `select_plan` are exported in this package. Their presence
does not expand supported shapes or imply historical performance applies.

## Build and validate

Opt in with `--group tp8_mc2` in `net/native_package/build.py`; existing K3
selection is unchanged. Configure the matching CANN root via `MC2_CANN_ROOT`
or the environment produced by its `set_env.sh`. The builder publishes both
compute Native entries, the CCU library, tuner and source/hash receipt together.
Use `CANNBOTDSL_NATIVE_BINARY_MODE=require` at runtime.

CPU contract check (does not import Torch/DSL or access a device):

```sh
python test/mega_recurrent_kda_replayssm_mc2/test_tp8_source_contract.py
```

CPU golden arithmetic comes directly from the repository ReplaySSM test at
master `3e5cf5b2cf3e90cb448299259f746d12e866bf14`. Generate it from the actual
saved CPU inputs and preserve its source identity and CPU environment. Use the
repository common `rtol=0.005, atol=0.005` criterion for the B4 extension; keep
the earlier `atol=0.00005` reports as additional diagnostics. The upstream
batch1 output exception is a separate case. Test full outputs and state,
unchanged checkpoint and poisoned graph replays.
Compute-only testing must use a separate probe without communication waits;
its success cannot substitute for testing the communication binary. Performance
requires complete per-call hardware Task spans, including packing, CCU and
synchronization, and max across all eight ranks before aggregation.
