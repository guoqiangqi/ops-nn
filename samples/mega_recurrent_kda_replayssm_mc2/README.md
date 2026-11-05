# TP8/B8 ReplaySSM M64/B1 + CCU-MS

This draft packages the TP8 producer and the r25 CCU path measured on 2026-11-05.
The existing pure ReplaySSM operator and the K3 selection are unchanged.

## Supported configuration

- Ascend 950, CANNBotDSL 0.8.0 Native, 32 AIC / 64 AIV.
- Exactly TP8 and **per-rank B8**, gathered B64; S8, N12, H7168, D128.
- M64/B1, eight publication/data chunks, complete contributions from all 8 ranks.
- Per-rank ReduceScatter input 7,340,032 bytes, output 917,504 bytes, BF16.
- Other TP/batch values fail explicitly. This is not batch-general support.

The compute stages retain the latest pure FP32-FMA mathematics. Output projection
writes the chunk-major communication input directly. The r25 ready control sends
base/token notifications before its original readiness checks. Eight data missions
and the original ready/finish/full-reader protocol remain; finish joins ready/data
on the existing data stream. No AIV network or packing kernel is added.

## Operator interface

```python
from ops.mega_recurrent_kda_replayssm_mc2 import mega_recurrent_kda_replayssm_mc2

output = mega_recurrent_kda_replayssm_mc2(
    *original_18_tensors, scale, lower_bound, rms_norm_eps, group=rs_group,
)
```

The original 18 tensors and three scalars keep their order. `rs_group` is the
caller's existing full eight-rank CCU-MS process group. Input is `[64,8,7168]`;
output is BF16 `[8,8,7168]`, already reduced/scattered. Replace computation **and**
its trailing RS together. Commit and AllGather stay in the caller.
Conv/replay buffers update in place; the checkpoint is read-only. Six projection
weights retain their original NZ storage. A complete-call opaque boundary retains
these readonly tensors and declares the four mutable states and CCU buffers.
Hidden/checkpoint storage and layer roots must stay stable; contents remain live.

The operator owns only its cached plan and buffers. Existing framework warmup,
graph capture/release, process-group creation/destruction, and reservation remain
in the calling framework; this sample does not run a validation lifecycle in the
operator. Prepare resources through the framework's eager warmup before capture.
The existing cache-clear utility is optional teardown support after users retire
their graphs, not a new step required in the mathematical invocation. Calls using
the same binding reuse output/workspaces and must be serialized.

Configure `HCCL_OP_EXPANSION_MODE=CCU_MS`, `HCCL_USE_NEW_SELECTOR=1`, the packaged
strict `HCCL_TUNER_PLUGIN`, and `CANNBOTDSL_NATIVE_BINARY_MODE=require` before group
initialization. The tuner rejects non-MS candidates; actual engine evidence must
still be checked on the target system.

## Standard Native/wheel build

```sh
python net/native_package/build.py --group tp8_mc2 --target dav-3510
python -m unittest discover -s test/mega_recurrent_kda_replayssm_mc2
```

The opt-in group publishes the B8 compute entry, the pure reference entry,
CCU library, strict tuner, source/hash receipts and Native metadata together.
Use the matching configured CANN toolkit (`MC2_CANN_ROOT` or its environment).
Do not infer arbitrary-B Native variants from internal historical classes.
The tests check the B8-only selector, original recurrence, and CPU/Torch fullgraph
storage/mutation contract with mocked compute/communication. CPU mocks do not
establish NPU math, communication support, or package hardware performance.

## Same-job hardware observation

Job `e209fe9fb9de4299` completed on 8 cards, exit 0. Every rank passed pre/post
original-golden math/state, readonly checkpoint, untouched Conv, eager/graph and
three NaN replay checks. All 24 profiles had zero ForeachCopy. Raw/CSV and all 240
actual model invocation Task sets, positive CCU instructions, source-flow roles,
CCU-MS engine contexts and the original device clock metadata were audited.

| Path | Complete own-device Task span, max8 then fixed calls1..9 median (us) |
|---|---:|
| Original pure API + original recipe whole CCU-MS RS | 430.462 |
| Same-producer MC2 serial | 491.402 |
| MC2 overlap | 402.435 |

This single observation is 6.51% below the native baseline and 18.10% below the
same-producer serial control. All 10 calls and original waits were retained.
Separate original MIX and whole-HCOM component medians are 246.125/179.880 us;
component medians must not be added. The historical 37.004 us RS is not substituted
for this run. In the selected RS-median call, rank2's 179.880 us includes 148.615 us
before the first Loop; the exact cause of that interval is not established.

The hardware run used the same compute mathematics, r25 CCU source and stream
joins; the packaging/opaque-host consolidation is checked separately. It is not
an installed-wheel hardware run or proof of stable gains. Keep this PR draft
until the resulting package and stability are validated in the target workflow.

## 2026-11-05 standard package build

The standard ARM Native/wheel build completed with exit 0 in an isolated device-free
namespace using the pinned 0.8.0 SDK. It produced
`cannbot_arena_net-0.3.0-cp311-cp311-linux_aarch64.whl` (2,705,801 bytes), SHA256
`02d794ec029916c659cc1dd26af09f6130c47a4261111dc3c30f7327863f2186`.
All 22 RECORD payload files, four ARM ELF libraries, the 39-argument/six-NZ Native
contract, and the exact published runtime/CCU sources were checked remotely and
the downloaded wheel RECORD/source was independently checked locally. Three CPU
contract tests passed, including actual Torch fullgraph with mocked compute and
communication. The isolated source snapshot used an explicit two-operator catalog;
the repository's original catalog and K3 group were not changed. Validation
receipts and raw profiles are retained outside the source repository.
This build is separate from the source-level hardware run above; installed-wheel
hardware validation and stable-gain selection remain pending.
