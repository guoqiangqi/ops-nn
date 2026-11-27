# Hardtanh backward Host golden regression

Run from the repository root with NumPy, ml_dtypes and CPU PyTorch installed:

```bash
python3 activation/hardtanh_grad/tests/host/test_aclnn_golden_selection.py
```

The tests call the actual ACLNN and kernel golden entrypoints. An independent
CPU reference differentiates the PyTorch forward Hardtanh operation in float64
and converts the selected gradient to the input dtype for finite features. NaN
features are checked separately against the kernel DAG's explicit NaN mask:
the gradient must be retained. Forward autograd's NaN convention differs.
Cases cover FP16/BF16/FP32,
NaN/Inf upstream gradients, NaN features, endpoints and two bounds, scalar/1D/2D/8D
and noncontiguous inputs, scalar tensor parameters and unchanged inputs/output buffer.
Finite controls also retain the existing kernel golden behavior.

These tests exercise Host reference functions; they do not call the CANN ACLNN
API, compile kernel code or run NPU accuracy tests.
