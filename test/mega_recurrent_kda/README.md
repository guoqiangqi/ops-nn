# Mega KDA: pytest-only validation

Development repo: `/home/w00947517/liuqingsong/cannbot-dsl_8`.
Python: `/opt/conda/envs/wjf/bin/python`, installed `cannbot-dsl==0.8.0`.
CANN: `/home/w00947517/Ascend921/cann-9.2.1/set_env.sh`.

Run `bash test/mega_recurrent_kda/run_pytest.sh` for every rejection case and exactly
10 representative functional cases (8 Mega and 2 Commit). No TTK or performance.
`-m 'interception and not npu'` selects only CPU/Meta preflight; it is not NPU precision.
`-m interception` runs every rejection case, including actual NPU atomicity checks.
`-m functional` selects exactly P01..P10. No unavailable-device skip is used.

`cases.json` retains all 38 current designed rejection IDs; I-50/51/52 explicitly test
the native core guard, since Mega has no public core argument. Additional PA/TH,
Commit, scalar and alias boundaries are parametrized in test_interception.py.
Former S7 / non-TP-multiple batch rejections are valid in the new interface.

Functional cases cover all 3 TP sizes, original optimized S8 schedules, equal-length
TH, arbitrary/ragged TH, S1/S7/S33, independent PA strides and ordinary slot zero,
FP32 U, five return values and aliases, readonly Mega checkpoints, record capacities
above actual length, untouched gaps/tails, and Commit zero/partial/full prefixes.
The old pytest tolerance is retained, including output atol=5e-5 for model-batch-1 S8;
other Mega outputs use atol=rtol=0.005 and Commit atol=rtol=1e-6.

`inputs.py` contains deterministic CPU inputs and stride-preserving NPU copies.
`reference.py` keeps the dense/PA/TH recurrence and Commit math; original independent
FP64/FP32 projection/Conv code remains in reference_fp64.py/reference_fp32.py.
Only the explicitly requested FP32 U storage and PA/TH layout boundary differ from
the previous ABI. References never consume captured device values.

Provenance, source/package hashes, per-case records, JUnit and logs are written to
MKDA_RUN_DIR outside the repo. Pytest bytecode/cache and all intermediate results
stay outside source. The old Snapshot/Replay trees were externally backed up before
the Replay implementation was renamed to mega_recurrent_kda.

40021 validation: device 0 exposes 28 AIC cores. P01/P03/P07/P08/P10 use
28 cores here; their original 32-core requests are preserved in external baseline
evidence and are not claimed as validated on this device. No tolerance/reference
change is made. Interception count is 79; functional count remains exactly 10.
