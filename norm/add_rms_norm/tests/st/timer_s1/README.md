# Timer-S1 AddRmsNorm ST Tests

This folder contains Timer-S1-oriented validation tests for `aclnnAddRmsNorm`.

These tests compare:

```text
decomposed Add + RMSNorm
torch add + torch_npu.npu_rms_norm
torch_npu.npu_add_rms_norm
```

## Files

```text
add_rms_norm_aclnn_test.cpp
benchmark_add_rms_norm_micro.py
validate_add_rms_norm_correctness_perf.py
```

## Main Validation Command

In the development container:

```bash
python validate_add_rms_norm_correctness_perf.py \
  --warmup 30 \
  --iters 300 \
  --json-out /tmp/add_rms_norm_correctness_perf_suite.json
```

Run extra performance coverage:

```bash
python validate_add_rms_norm_correctness_perf.py \
  --include-extra-perf \
  --warmup 30 \
  --iters 300 \
  --json-out /tmp/add_rms_norm_correctness_perf_suite_extra_perf.json
```

## CMake Build

The standalone ACLNN C++ test is wired into CMake but disabled by default so
normal ops-nn builds do not require an installed custom operator. Enable it
explicitly when validating on an Ascend machine:

Replace `${ASCEND_HOME_PATH}` with the actual CANN installation path in your
environment if the variable is not exported.

```bash
cmake -S . -B build \
  -DENABLE_TEST=ON \
  -DADD_RMS_NORM_BUILD_TIMER_S1_ST=ON \
  -DADD_RMS_NORM_ASCEND_HOME=${ASCEND_HOME_PATH} \
  -DADD_RMS_NORM_CUSTOM_OPAPI_ROOT=${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api

cmake --build build --target add_rms_norm_timer_s1_aclnn_test -j
cmake --build build --target run_add_rms_norm_timer_s1_aclnn_test
```

The CMake target links:

```text
ascendcl
nnopbase
cust_opapi
```

## Target Shape

```text
x1/x2: [1, 360, 1024], BF16
gamma: [1024], BF16
```

## Pass Criteria

Correctness:

```text
all required allclose comparisons have fail_count == 0
```

Performance:

```text
fused vs decomposed Add+RMSNorm: >= 30% median speedup
fused vs add+npu_rms_norm:       >= 5% median speedup
```
