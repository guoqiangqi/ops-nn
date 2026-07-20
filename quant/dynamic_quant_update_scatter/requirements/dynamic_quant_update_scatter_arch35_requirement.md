# DynamicQuantUpdateScatter Ascend 950 Requirement

## Goal

Add a native DAV_3510 (`arch35`) implementation of `DynamicQuantUpdateScatter` using AscendC RegBase programming.
The existing Ascend 910B/910_93 and Kirin implementation must remain unchanged.

## Functional Definition

For each quantized row in `updates`, optionally apply `smooth_scales`, calculate a symmetric INT8 scale, quantize the
row, and scatter the quantized row and its FP32 scale into the in-place `var` and `var_scale` tensors.

```text
smoothed = updates_row * smooth_scales             # optional
amax = max(abs(smoothed))
scale = amax / 127
multiplier = 127 / max(amax, 1e-12)
quantized = round_to_nearest_even(smoothed * multiplier)
```

An all-zero row produces an all-zero INT8 row and a scale of zero.

## Interface and Support Range

- `var`: required INT8 ND tensor, updated in place.
- `var_scale`: required FP32 ND tensor, updated in place.
- `indices`: required INT32 or INT64 ND tensor with rank 1 or rank 2.
- `updates`: required FP16 or BF16 ND tensor.
- `smooth_scales`: optional tensor with the same dtype as `updates`.
- `reduce`: required string. The update path accepts `"update"`; compatibility values `"none"` and an empty string
  follow the existing A2 tiling behavior.
- `axis`: scatter dimension. Its normalized value must be an inner dimension in `[1, rank - 2]`; `-2` is the
  primary public use.

Shape relations:

- `var`, `var_scale`, and `updates` have the same rank, at least 3.
- `var_scale` matches `var` on every dimension except its last dimension, which is 1.
- `updates.shape[0] == indices.shape[0]` and `updates.shape[0] <= var.shape[0]`.
- `updates` matches `var` on every dimension except dimension 0 and `axis`.
- `updates.shape[axis] <= var.shape[axis]`.
- Rank-2 `indices` has shape `[updates.shape[0], 2]`.
- `smooth_scales`, when present, has shape `[updates.shape[-1]]`.
- The merged INT8 tail after `axis` is 32-byte aligned.
- All dimensions are positive and all shape products fit in signed 64-bit integers.

Index values must select valid output ranges. Scatter ranges must not overlap; duplicate destinations have undefined
multi-core update ordering and are outside the supported deterministic contract.

## Architecture Requirements

- Target: Ascend 950, `DAV_3510`, repository directory `arch35`.
- The vector compute body must use RegBase `RegTensor` and `MaskReg` APIs inside `__VEC_SCOPE__`.
- FP16/BF16 inputs are converted to FP32 for smooth multiplication, absolute maximum reduction, scale calculation,
  and quantization multiplication.
- Large last dimensions must be tiled and must not require a complete row to fit in UB.
- Tail GM-to-UB copies use exact-byte `DataCopyPad`; `rightPadding` is based on one 32-byte block.
- A complete scatter row group, including all quantized subrows in its merged tail, must stay on one core.
- Queue allocation/free and vector/MTE event synchronization must remain paired.

## Required Deliverables

- Ascend 950 host tiling and RegBase kernel routing.
- Ascend 950 host tiling UT.
- Requirement file and design document.
- NumPy benchmark/golden script and standard TTK golden/input plugin.
- `spec.yaml` and arch35 ST CSV.
- Test result record, raw functional result, functional XLSX, and issue archive CSV.

## Acceptance Criteria

- Golden benchmark self-test passes.
- Python, YAML, JSON, CSV, and `git diff --check` validation passes.
- Ascend 950 host UT executes the arch35 test source and passes.
- All four FP16/BF16 and INT32/INT64 kernel objects build for Ascend 950.
- A clean package is installed before device conclusions are made.
- Repository source, deployed source, build objects, and deployed objects pass freshness checks.
- Critical and low ST cases pass in release-binary mode with memory checks enabled.
