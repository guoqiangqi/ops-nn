<!-- codespell:ignore Silu -->

# FusedLinearSilu Example

Run after the custom package is built and installed:

```bash
bash run.sh
```

The example creates BF16 input files, calls `aclnnFusedLinearSilu`, copies the output back, and compares it with a NumPy golden result.
