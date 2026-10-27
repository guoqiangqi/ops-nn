# InplaceApplyPowerSign regression

The Golden calls TensorFlow `ResourceApplyPowerSign` on private resources and casts both complete outputs to the original state dtypes. Run the CPU checks with TensorFlow, NumPy and ml_dtypes installed:

```bash
python3 -B -m unittest discover -s optim/inplace_apply_power_sign/tests/assets -p 'test_*.py'
```

The frozen regression CSV contains 1149 enabled cases (SHA256 `af48566e2cbe535d1245010a49810a26c337e1aa0d95f4fb70d091c6bbc1e7a8`). Its existing manual-input paths remain part of the frozen external fixture dependencies; preserve their payload hashes when preparing a test environment.

Device inputs support FP16, BF16 and FP32. FP64 in the CPU reference checks is used for diagnostics and framework precision promotion only. Historical device results and their tested package versions are documented in the PR; they do not establish acceptance of a newly built package. The Host workspace tests exercise both empty and nonempty tensors and an insufficient workspace-output container.
