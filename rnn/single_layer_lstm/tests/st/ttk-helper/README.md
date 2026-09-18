# Backward CUDA scoring

This directory ports the direct backward scoring dependency slice from
`feat/single-layer-lstm-a5rnn-v2` at `5c917a24c65a430c53d20d698ebb62a115e43943`.
It accompanies the public ACLNN testkit in `../npu-vf-testkits/`.

- `common/legs_common.py`: declared-width inputs and shared forward/backward reference dispatch.
- `common/scorer_lift.py`: the existing TTK L2 comparator adapter, with unchanged thresholds.
- `common/score_two_legs.py`: NPZ decoding and slot-by-slot judging utilities.
- `gpu-refleg/forkrun/score_d_fork.py`: direct CPU FP64 / row-dtype CUDA scoring of stored NPU dumps.
- `gpu-refleg/refside.py`: reference denominator diagnostics; those alone do not prove special masks.
- `gpu-refleg/mem_gate.py`: shared-server host-memory admission estimates.

The three small Python forwarding modules under `gpu-refleg` load `common` implementations.
The pre-existing `npu-vf-testkits/tests/forward500/legs_common.py` remains an immutable,
hash-pinned historical forward input fixture. Its pinned bytes are not changed by this port.

Use the same declared `grad_seed_dtype` for all three legs. The current testkit rejects a missing
seed width or missing autograd graph. CUDA ATen fallback is permitted after a cuDNN refusal and
recorded as `aten`; `aten+cudnn` denotes backend-enabled dispatch, not a kernel trace.

Run from this directory with explicit absolute paths:

```sh
PYTHONPATH=/absolute/path/to/npu-vf-testkits TTK_ROOT=/absolute/path/to/ops-test-kit \
  /absolute/path/to/torch2121-cu132/bin/python gpu-refleg/forkrun/score_d_fork.py \
  --csv /absolute/path/to/backward.csv --backward --rows 12,256,371 \
  --npu-dir /absolute/path/to/npu --manifest /absolute/path/to/npu_manifest.jsonl \
  --out /absolute/path/to/new-score.jsonl
```

The scorer consumes the donor manifest/NPZ protocol; it does not build or run the NPU operator.
Qualify the environment, selected ACLNN DSOs/OPP and input hashes before using new dumps.
Pin PyTorch 2.12.1+cu132, CUDA 13.2 and cuDNN 9.20.0 for comparison with the retained reports,
with TF32 allowed. The command itself does not install or enforce that environment.
Archive the source commit, CSV/scorer/library/input hashes and effective backend flags per run.
Do not count missing dumps or memory deferrals as PASS.

The donor's 499/500 backward result and stress6 6/6 result remain donor evidence. No numerical
result is inherited for the integrated MR commit, whose forward reduction differs.
