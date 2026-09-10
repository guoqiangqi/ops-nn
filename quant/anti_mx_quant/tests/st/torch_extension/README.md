# AntiMxQuant torch extension system tests

The executable migration matrix is shared with
[the torch extension tests](../../ut/torch_extension/README.md). It covers real
NPU eager/graph execution and independent FP4/FP8 golden results without
duplicating the existing Ascend C host/kernel test suite.

Install the operator-local wheel, source CANN and use an Ascend 950/960 device.
From `quant/anti_mx_quant/tests/ut/torch_extension`, run:

```bash
ANTI_MX_QUANT_TEST_PACKAGE=cann_ops_nn_anti python -m pytest -q -rs test_anti_mx_quant_torch_extension.py -k npu
```

The legacy comparison is separate from the independent golden tests. Missing
legacy registration or an incompatible torchair installation is recorded as a
skip for the affected cases. Kernel, adapter and converter execution failures
are not converted into skips.
