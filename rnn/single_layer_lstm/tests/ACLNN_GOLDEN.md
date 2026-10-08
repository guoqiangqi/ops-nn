# LSTM ACLNN golden paths

The canonical `tests/assets/golden.py` entries register `aclnnLSTM` and
`aclnnLstmBackward` with the same TestSpec mechanism used elsewhere in ops-nn.
The original VF registrations, CPU FP64 oracle and CUDA references remain.
The test framework's ACLNN backend executes the two-phase public APIs; these
golden functions never call an NPU implementation to produce expected values.

Forward arguments follow `aclnnLSTMGetWorkspaceSize` (input, params, hx), not
the VF order (input, hx, params). Results are ten groups: output, hy, cy,
iOut, jOut, fOut, oOut, hOut, cOut, tanhCOut. Each saved list has one time-first
`[T,B,H]` tensor per layer, regardless of batchFirst. Eval returns empty lists.

Backward arguments follow `aclnnLstmBackwardGetWorkspaceSize`, including the
seven saved lists. Results are four groups: dx, dhPrev, dcPrev, dparams. The
last group retains the original per-layer parameter order; do not include the
three forward results in an ACLNN backward expected-output list. Optional
dy/dh/dc are treated as zero. Smoke cases request all four gradient groups.

The backward reference is an ideal FP64 end-to-end derivative, matching the
existing VF oracle. It recomputes from input/hx/params, validates cache shapes
and dtypes, and assumes caches come from that same forward configuration.
It does not score independently randomized cache inputs. In a full nonzero
device test, obtain the seven lists from `aclnnLSTM(train=True)` on the same
device, keep their declared dtype, then pass them to `aclnnLstmBackward`.
Narrow-type 950 kernels likewise replay forward states internally.

The ACLNN smoke CSVs use zero input/state/parameters and analytically coherent
caches: i=f=o=0.5, g=h=c=tanhc=0. They cover three dtypes, both layouts and
one/two layers with nonzero dy/dh/dc. This avoids invalid random cache inputs
while exercising public API registration and output grouping. Existing 466
VF cases retain broad nonzero end-to-end coverage. The smoke CSVs use the
repository's nested TensorList representation; validate support with the
installed TTK version before treating them as device test evidence.

The existing VF scoring policy remains `cross_check/L2`. The new ACLNN
specs use the ACLNN harness precision configuration; they do not request a
three-party comparison without a matching CUDA adapter. These files do not
invent numerical thresholds or substitute a CPU result after a device error.
No kernel or production API changes are required for this registration fix.

CPU regression command from the repository root:

```sh
python3 -m pytest -q rnn/single_layer_lstm/tests/ut/assets/test_lstm_aclnn_golden.py
```

Run each new `tests/st/ttk_aclnn_lstm*_smoke.csv` with the installed TTK ACLNN
backend, using the respective canonical golden entry and the candidate's
operator package. The two ACLNN symbols must come from the package being
tested, not an older installed library. Actual TTK/device execution is a
separate check from these CPU oracle regressions.
