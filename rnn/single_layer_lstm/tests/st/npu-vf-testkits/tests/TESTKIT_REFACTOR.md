# Testkit structure refactor — 2026-09-17

This file preserves the **initial layout-only validation**. The subsequent
public backward wiring and H=0 rejection change the adapter and its identity;
see [current ACLNN wiring validation](ACLNN_WIRING_VALIDATION.md). Statements
below about byte-identical adapters, forward-only coverage, and waiting to push
describe that earlier checkpoint, not the current candidate.

Source base: `c19b855ec9178c1c3736c88e5eb665fab3fb8d02`, branch
`codex/lstm-forward-precision-20260916`, plus this uncommitted testkit-only refactor.
No production operator, input generator, CSV, judge, Python entrypoint or numerical
formula changed. The default ACLNN adapter implementation is byte-identical to
the base; its registration only changes the header include path.

## Checks completed

- Local source-selection/layout contracts: **9/9**.
- Existing CPU forward500 harness contracts: **44/44** (not 44 precision cases).
- Same layout contracts on a5r/xc-lane1: **9/9**, not an additional unique suite.
- Default ACLNN extension: real CMake configure, compilation, linking and Python
  import succeeded on a5r/xc-lane1.
- Imported `_C.forward_backend == "aclnn"`; VF-shaped schema remains registered.
- Real `compile_commands.json` contains exactly three host TUs:
  `extension.cpp`, `bindings/lstm_aclnn_register.cpp`, `adapters/lstm_aclnn.cpp`.
  None has `-xasc`; no diagnostic TU is selected.

Build environment: CANN 9.1.0, its bisheng driver (ordinary host C++ mode),
Python 3.13.14, Torch 2.12.0+cpu, torch_npu 2.12.0. Architecture selection:
`NPU_ARCH=ascend950`. No device computation was launched by these checks.
This is the NPU-side bridge build environment, not the GPU reference environment.

New extension SHA256:
`536bd4399cbd4515292de82e4f640a894cc17f64fcbdd5f40ddc649d73f1dc99`.

Isolated remote source/build root:

```text
a5r / xc-lane1:
/home/xc/vflstm-lane1/l0op-mr10108-20260916/testkit-refactor-20260917/
  rnn/single_layer_lstm/tests/st/npu-vf-testkits/
    configure.log
    build.log
    build/aclnn/compile_commands.json
    npu_vf_testkits/_C.abi3.so
```

## Limits

The l0op/raw diagnostic source selections are checked, but those two extensions
were not rebuilt or run in this refactor verification. No new forward500,
backward or performance run was performed. Historical numerical receipts remain
bound to their original extension/ACLNN/OPP hashes, not this new extension.
The previous tested artifacts were not overwritten. No commit or push was made
for this refactor; the instruction to wait for the six outstanding scores before
pushing still applies.

## Local reproduction

From the testkit root (cmake required):

```sh
python -m unittest discover -s tests -p test_source_layout.py -v
cd tests/forward500
python -m unittest -v test_reference_forward500 test_score_full500 \
  test_backend_contract test_aclnn_identity test_vendor_access
```

The second suite additionally needs Torch and NumPy in the selected Python environment.
