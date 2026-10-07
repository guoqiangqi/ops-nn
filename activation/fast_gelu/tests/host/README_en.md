# FastGelu golden Host regressions

From the repository root, install NumPy, PyTorch (CPU is sufficient), and
`ml_dtypes`, then run:

```bash
python3 activation/fast_gelu/tests/host/test_scalar_golden.py
```

Three unittest methods make 81 calls to the actual `fast_gelu_golden`:
21 zero-dimensional inputs, 54 existing tensor controls, and 6 empty tensor
shape controls. They cover FP16, FP32, BF16, positive and negative values,
signed zero, ranks 0/1/2/8, and contiguous and strided inputs.

The independent numerical reference is CPU FP64
`torch.nn.functional.silu(1.702 * x) / 1.702`, cast to the input dtype.
Assertions check dtype, the original input shape (including `()` for scalars),
and unchanged input bytes and shape. Empty tensors check the output shape
and dtype; they do not provide numerical accuracy evidence.

These are Host reference-function tests. They do not invoke the CANN SDK,
the ACLNN API, an NPU kernel, or the TTK device comparison path.
