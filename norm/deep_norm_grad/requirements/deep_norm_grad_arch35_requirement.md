# DeepNormGrad Ascend 950 Requirement

## Goal

Add a native DAV_3510 (`arch35`) implementation of `DeepNormGrad` using AscendC regbase programming while keeping
the existing Ascend 910B/310P implementation unchanged.

## Functional Definition

For `h = alpha * x + gx` and `normalized = (h - mean) * rstd`:

```text
tmp = dy * gamma
dgx = rstd * (tmp - mean_D(tmp) - normalized * mean_D(tmp * normalized))
dx = alpha * dgx
dbeta = reduce_N(dy)
dgamma = reduce_N(dy * normalized)
```

`N` is the product of the leading dimensions before `gamma`; `D` is the flattened `gamma` shape.

## Interface and Support Range

- Inputs `dy/x/gx/gamma`: same dtype, one of `float32`, `float16`, `bfloat16`.
- Inputs `mean/rstd`: `float32`.
- Outputs `dx/dgx`: same dtype and shape as `x/gx`.
- Outputs `dbeta/dgamma`: `float32`, same shape as `gamma`.
- `dy` rank: 2 to 8; `gamma` rank: 1 to 7; `dy.rank > gamma.rank`.
- All dimensions are positive. `gamma` matches the trailing dimensions of `dy`.
- Attribute `alpha`: optional float, default `0.3`.
- Shape and dtype behavior must match the existing A2 operator definition.

## Architecture Requirements

- Target: Ascend 950, `DAV_3510`, repository directory `arch35`.
- Kernel must use regbase vector programming and FP32 accumulation.
- Large D must be processed in tiles; the implementation must not require a whole row to fit in UB.
- `DataCopyPad.rightPadding` must use 32-byte block alignment.
- Reductions must use the original valid D length and tail masks.
- Regbase reduction scratch must hold at least two FP32 vector registers.
- `dgamma/dbeta` writes must be race-free.

## Delivery Requirements

- arch35 host tiling and kernel implementation.
- Ascend 950 build/config routing and tiling UT.
- Requirement file, design document, benchmark/golden script, `spec.yaml`, test-result record, and issue archive CSV.

## Acceptance Criteria

- Golden script self-test passes.
- `spec.yaml` and binary JSON parse successfully.
- arch35 host UT passes when the repository UT environment is available.
- ascend950 opkernel build succeeds.
- Device functional claims are made only after a newly built package is installed and source/binary freshness is
  verified.
