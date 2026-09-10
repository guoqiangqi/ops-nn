# AntiMxQuant torch extension system tests

The executable migration matrix is shared with
[the torch extension tests](../../ut/torch_extension/README.md). It covers real
NPU eager/graph execution and independent FP4/FP8 golden results without
duplicating the existing Ascend C host/kernel test suite.

Install the operator-local wheel, source CANN and use an Ascend 950/960 device.
From `quant/anti_mx_quant/tests/ut/torch_extension`, run:

```bash
TASK_QUEUE_ENABLE=2 ANTI_MX_QUANT_TEST_PACKAGE=cann_ops_nn_anti \
TORCH_EXTENSIONS_DIR=/tmp/anti_mx_quant_ext_exec_release \
  python run_tests.py --require-graph -q -rs -p no:cacheprovider -k npu
```

For the supplied `yanzhi` environment, also pass `--torchair-hint-compat` to
enable the process-local PyTorch symbol alias described in the linked test
README and set `TASK_QUEUE_ENABLE=2`. Both the adapter's singleton stride
adjustment and nonzero-offset clone have been removed at the user's request.
The installed older torch_npu requires upstream updates for V1 singleton
handling and V1/V2 FP4 offsets. The full matrix can fail on these known upstream
issues; all corresponding test cases remain unchanged. The linked test README
provides an explicit four-case zero-offset smoke selection for this environment.
To validate direct converter structure checks followed by real NPU
compilation in the same process, omit `-k npu`; the shared fixture initializes
GE before the first compatibility query.

The six numerical graph cases cover FP8 E4M3FN/E5M2, FP4 E2M1/E1M2, FP4
nonzero storage offset, explicit `None`, dtype aliases, and packed `(1, 1)`
and `(2, 1, 1)` shapes. Each compares compiled output with both eager output
and an independent CPU golden using exactly representable inputs and scales.

The legacy comparison is separate from the independent golden tests. Missing
legacy registration is recorded as a skip for the affected cases. With
`--require-graph`, incompatible TorchAir dependencies fail. Kernel, adapter,
GE initialization and converter execution failures are not converted into skips.
