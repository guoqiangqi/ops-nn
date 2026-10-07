# GeluGradV2

English | [简体中文](./README.md)

This directory contains only the aclnn interface corresponding to the GeluGradV2 operator. If you want to contribute the AscendC implementation of this operator, refer to the [contribution process](../../CONTRIBUTING_en.md).

## Run the Host Golden Regression

Install NumPy, SciPy, CPU PyTorch, and ml_dtypes, then run from the repository root:

```bash
python3 activation/gelu_grad_v2/tests/host/test_approximate_mode.py
```

The tests call the registered kernel golden on CPU and compare both approximate
modes with automatic differentiation of forward GELU. They cover three floating
types, gradient weights, noncontiguous inputs, scalars, empty tensors, and
eight-dimensional tensors. Default mode and explicit none are compared byte for
byte. Both modes explicitly restore the input dtype, so FLOAT32 output is float32
regardless of NumPy version. Host tests do not replace NPU operator ST or device
accuracy validation.
