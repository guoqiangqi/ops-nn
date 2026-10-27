# ApplyProximalGradientDescent regression

The Golden calls TensorFlow `ResourceApplyProximalGradientDescent` and casts the complete result to the declared output dtype, or the input state dtype when output metadata is absent. The regression CSV contains 1684 cases for FP16 and FP32. FP64 is used only by CPU reference diagnostics and framework precision promotion; it does not add device dtype support.

Keep the original full-regression and exception CSV payloads and thresholds unchanged. The 16 exception cases have design/QA evidence, not 16 device-execution results.

Host checks cover matching shapes and dtypes, ND format, scalar parameters and representable tensor sizes. Coefficient-value checks that require ValueDepend/TilingInputsDataDependency/schema registration changes are outside this patch.

Run CPU Golden checks in an environment with TensorFlow and NumPy:

```bash
python3 -B -m unittest discover -s optim/apply_proximal_gradient_descent/tests/assets -p 'test_*.py'
```

The CSV and Golden require TensorFlow and the native TTK plugin protocol. Historical device results and their tested package versions are documented in the PR; they do not establish acceptance of a newly built package.
