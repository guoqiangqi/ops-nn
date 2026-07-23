# DeepNormGrad Ascend 950 Design

## 1. Overview

The arch35 implementation uses one general tiled strategy for the complete A2 shape range. It avoids the full-row UB
restriction by processing D in tiles of at most 4096 elements. All normalization-gradient arithmetic and reductions
use FP32.

## 2. Mathematical Decomposition

Let:

```text
h = alpha * x + gx
z = (h - mean) * rstd
t = dy * gamma
s1 = mean_D(t)
s2 = mean_D(t * z)
```

Then:

```text
dgx = rstd * (t - s1 - z * s2)
dx = alpha * dgx
dgamma = reduce_N(dy * z)
dbeta = reduce_N(dy)
```

This form reuses the saved `mean/rstd` and is equivalent to LayerNorm backward on `h`.

## 3. Tiling

The host flattens the tensor into `[N, D]`, where `D = gamma.shape_size` and `N` is the product of the leading
dimensions. It computes:

- `backwardBlockDim`: rows distributed across AIV cores.
- `rowsPerCore`: contiguous row count per backward core.
- `gammaBetaBlockDim`: D segments distributed across AIV cores.
- `colsPerCore`: output-exclusive D segment, aligned to a 32-byte input block.
- `tileLength`: UB-derived, vector-aligned, capped at 4096.

Kernel block dim is the maximum of the row and column stage block dimensions. No user workspace is required.

## 4. Kernel Stages

### 4.1 dx/dgx stage

Each active core owns a set of rows. For every row:

1. Load saved `mean/rstd`.
2. First D pass: compute tiled `t` and `t*z`, reduce each tile, and accumulate two FP32 row scalars.
3. Scale the scalars by `1/D`.
4. Second D pass: recompute `t/z`, calculate `dgx`, then calculate `dx = alpha*dgx`.

The two-pass method supports arbitrary D without a D-sized workspace.

### 4.2 dgamma/dbeta stage

Each active core exclusively owns a D interval. For each tile in that interval it initializes FP32 accumulators, scans
all N rows, and writes `dgamma/dbeta` directly. Exclusive column ownership removes atomics and cross-core reduction.

## 5. UB and Alignment

Large buffers per tile are six dtype buffers (`dy/x/gx/gamma/dx/dgx`) and four FP32 buffers
(`calc0/calc1/dbeta/dgamma`). The host derives capacity from the platform UB size and reserves space for scalar and
reduction scratch buffers.

Input tail padding is aligned to `32 / sizeof(T)` elements, so `rightPadding` is always smaller than one 32-byte block.
Vector computation and reduction use the original tile element count. The reduction scratch is fixed at
`2 * VL_FP32` elements to cover full-register reads.

## 6. Numerical Behavior

- Inputs are converted to FP32 in vector registers.
- Both row reductions and N-axis accumulations are FP32.
- `float16/bfloat16` rounding occurs only when storing `dx/dgx`.
- `dbeta/dgamma` remain FP32.

## 7. Build Routing

- A2 tiling remains under `op_host/arch22` and the existing root A2 kernel remains unchanged.
- Ascend 950 tiling is under `op_host/arch35`.
- Ascend 950 kernel source is `op_kernel/arch35/deep_norm_grad.cpp`.
- `op_kernel/CMakeLists.txt` routes old compute units to the root kernel and `ascend950` to arch35.

## 8. Risks and Verification

- Very large N with very small D makes the D-owner stage scan N rows per active column core; correctness is preserved,
  but performance must be measured on device.
- Device validation requires a clean package build, installation, and freshness comparison against deployed vendor
  sources/binaries.
