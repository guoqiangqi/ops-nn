# Overflow regression

Generate deterministic inputs and FP64 reference outputs outside the repository:

```bash
python3 generate_overflow_cases.py /tmp/centralization_overflow/cases
```

Run `regression.csv` in TTK Kernel mode against the newly built Centralization package using
`ASCEND_CUSTOM_OPP_PATH`. Use `--compare=close --dump=in,out,golden --dump-format=npy`, one device
and one worker. Run from a TTK checkout under the temporary directory so generated kernels,
logs and dumps also stay there. `performance.csv` contains ordinary FP16/FP32 controls for
before/after timing with warmup and repeated execution on the same device.

Check the actual device inputs and outputs, not only TTK's summary status:

```bash
python3 verify_overflow_results.py results.csv \
    /tmp/centralization_overflow/cases/regression.csv /path/to/ttk-dumps
```

The verifier rejects missing execution results and checks NaN/Inf propagation as well as
finite precision. Large constant inputs must produce zero within the absolute tolerance.
The subnormal cases check the output tolerance, not bitwise preservation of subnormal values.

FP32 uses a shared power-of-two input scale for the complete reduction, including all cores.
Only the final sum is converted back to a mean. The recovered finite mean is bounded by the
FP32 range. Fast also bounds it by the row's input range; Generic and LargeTrailing check the
input range only for extreme finite means (above `FLT_MAX/P` in magnitude). This extra check
prevents large residuals on extreme constant inputs, at the cost of extra reads in that regime.
The scan stops as soon as the estimated mean lies within the range of values already read.
It is not applied to the final subtraction: a mathematically overflowing output may be Inf.
