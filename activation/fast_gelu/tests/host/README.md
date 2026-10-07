# FastGelu golden Host regressions

From the repository root, install NumPy, PyTorch (CPU is sufficient), and
`ml_dtypes`, then run:

```bash
python3 activation/fast_gelu/tests/host/test_scalar_golden.py
```

The two unittest methods make 75 calls to the actual `fast_gelu_golden`:
21 zero-dimensional inputs and 54 existing tensor controls. They cover FP16,
FP32, BF16, positive and negative values, signed zero, ranks 0/1/2/8, and
contiguous and strided inputs. The independent numerical reference is CPU FP64
`torch.nn.functional.silu(1.702 * x) / 1.702`, cast to the input dtype.
The assertions also check dtype, the existing flattened output convention,
and unchanged input bytes and shape.

These are Host reference-function tests. They do not invoke the CANN SDK,
the ACLNN API, or an NPU kernel.
