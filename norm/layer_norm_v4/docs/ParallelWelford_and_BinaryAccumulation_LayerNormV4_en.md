# Parallel Welford and Binary Accumulation for Long Reduction Axes: LayerNormV4

## 0. Prerequisites

This document describes the arch35 implementations of LayerNormV4, including the SplitR path for small A and large R. A is the product of dimensions before the normalization axes; R is the number of elements normalized per row.

Host code in `op_host/` selects a tiling template and calculates its parameters. Device code in `op_kernel/arch35/` loads tiles into the per-core unified buffer (UB), computes statistics, and writes normalized outputs. UB capacity constrains tile length, temporary storage, and double-buffered queues.

A tiling key identifies an algorithm and data type combination. Template registration priority is a separate number: templates are attempted in ascending numerical order. The key families below contain the supported type combinations, rather than one implementation for every integer in the interval.

| Key family | Algorithm | Template priority |
| --- | --- | --- |
| 800–822 | SplitR | 140 |
| 500–522 | Two-Pass Perf | 150 |
| 300–322 | Two-Pass | 200 |
| 400–422 | Parallel Welford | 4000 |

The shared `isRegBase` flag determines eligibility for register-based implementations. Vector width and UB block size are obtained through platform helpers. On Ascend 950 a vector contains 64 FP32 elements. Double buffering allows data movement and computation to overlap, at the cost of additional UB storage.

Floating-point addition is not associative. Summation order affects rounding, and subtracting nearby large quantities can lose significant digits. FP32 accumulation improves the behavior of FP16/BF16 inputs but does not make arithmetic exact.

## 1. Background

For each row of R elements, LayerNorm computes population statistics and applies an affine transform:

```text
mean = sum(x) / R
variance = sum((x - mean)^2) / R
rstd = 1 / sqrt(variance + epsilon)
y = gamma * (x - mean) * rstd + beta
```

Computing variance as `E[x²] - E[x]²` is sensitive to cancellation when the input has a large offset and small variance. Welford avoids this subtraction by updating centered statistics. Tree accumulation reduces the depth of summation for long reduction axes.

## 2. Architecture

The four key families dispatch to separate implementations through `op_kernel/layer_norm_v4_apt.h`. Welford and SplitR share buffer initialization, local statistics, normalization, and cache management in `LayerNormV4WelfordBase`. The whole-row Welford class controls row iteration. SplitR distributes one row across multiple cores and merges segment statistics.

Unmatched SplitR shapes continue through Two-Pass Perf, Two-Pass, and Welford template selection. The selected key also encodes the supported input and parameter data types.

## 3. Parallel Welford

### 3.1 Recurrence

For an incoming element x, update the running mean and unnormalized second central moment M2:

```text
delta = x - mean_old
mean_new = mean_old + delta / n
M2_new = M2_old + delta * (x - mean_new)
variance = M2 / n
```

Centering during updates avoids subtracting independently accumulated large squared moments. Finite precision and overflow limits still apply.

### 3.2 Device execution and tiling

Initialize local accumulators, process full tiles with `WelfordUpdate`, process the tail, and finalize population statistics with `WelfordFinalize`. Reload input tiles to apply normalization and gamma/beta. Statistics and normalization therefore require two input traversals.

Host tiling chooses an aligned tile length that fits input/output queues, gamma/beta queues, cached statistics, Welford state, and API temporary storage in UB. Shared code retains the original whole-row execution path.

### 3.3 Precision

Welford is especially useful for offset inputs whose variance is small compared with their squared mean. Local results and merged results still round to FP32; accuracy must be checked against the original Golden and tolerances.

## 4. Binary Accumulation for Long Axes

A sequential sum can repeatedly lose small contributions when they are added to a large partial sum. A balanced tree combines partial results with a shorter dependency depth, reducing accumulated rounding error. Two-Pass computes the mean and then centered squared deviations before normalization. Two-Pass Perf adds layout and reuse optimizations for its admitted shapes.

These implementations use vector reductions and temporary storage sized by tiling. Their geometry and UB checks remain independent of SplitR admission.

## 5. Algorithm Selection

### 5.1 Priority and SplitR admission

Templates are attempted in this order:

1. SplitR: priority 140.
2. Two-Pass Perf: priority 150.
3. Two-Pass: priority 200.
4. Welford: priority 4000.

SplitR uses the shared `isRegBase` platform check and excludes the V3 path. It does not add a deterministic-level restriction. Its shape conditions are:

```text
1 <= A <= floor(AIV_core_count / 4)
65536 <= R <= INT32_MAX
splitR = min(16, floor(AIV_core_count / A), floor(R / 16384))
splitR >= 2
```

For 64 AIV cores, A must be at most 16. Segment boundaries are aligned, and the last segment uses its actual element count.

Each core computes a segment mean and population variance and publishes them into separate workspace planes. Each GM record occupies one UB block. After `SyncAll`, `DataCopyPad<float, PaddingMode::Compact>` gathers the first float of each record into adjacent UB lanes. Each of the two planes occupies one vector; the factor two represents mean and variance, independently of double buffering.

At most sixteen segment statistics fit in one vector. The merge uses masked vector reductions:

```text
weight_s = count_s / R
mean = mean_0 + sum((mean_s - mean_0) * weight_s)
variance = sum(variance_s * weight_s + (mean_s - mean)^2 * weight_s)
```

Centering the mean around the first segment retains the large-offset precision fix. Normalizing counts before multiplying variance avoids the intermediate `variance_s * count_s` overflow. The squared mean-difference term remains subject to FP32 range limits. No general multi-level BatchNorm reduction scratch is required.

Each core normalizes its own input segment. Only the first segment writes mean/rstd. Workspace includes the system synchronization allocation plus the two statistic planes. Host UB budgeting reserves both compact vectors before selecting tile length.

### 5.2 Original template conditions

Welford requires `isRegBase`. Two-Pass additionally needs its tiling buffers to fit UB. Two-Pass Perf also checks row alignment and coupled row/column thresholds. These conditions describe eligibility, not priority: the first successful template in the order above supplies tiling.

### 5.3 Tradeoffs

Welford combines centered statistics with one statistics pass. Two-Pass uses an additional statistics traversal and a different temporary layout. Two-Pass Perf targets selected geometries. SplitR increases core utilization for small A and large R, adding workspace traffic and global synchronization. Shapes outside its threshold use the original templates.

## 6. Source Map

| File | Responsibility |
| --- | --- |
| `op_host/layer_norm_v4_split_r_tiling.cpp` | SplitR admission, UB budget, workspace and scheduling |
| `op_kernel/arch35/layer_norm_v4_split_r.h` | Segmentation, publication, compact gather, merge and normalization |
| `op_kernel/arch35/layer_norm_v4_welford_base.h` | Shared Welford buffers and computation |
| `op_kernel/arch35/layer_norm_v4_welford.h` | Whole-row Welford execution |
| `op_host/layer_norm_v4_welford_tiling.cpp` | Welford tile selection |
| `op_kernel/arch35/layer_norm_v4_two_pass.h` | Two-Pass computation |
| `op_kernel/arch35/layer_norm_v4_two_pass_perf.h` | Optimized Two-Pass computation |
| `op_host/layer_norm_v4_regbase_two_pass_tiling.cpp` | Two-Pass tiling |
| `op_host/layer_norm_v4_regbase_two_pass_perf_tiling.cpp` | Two-Pass Perf tiling |
| `op_kernel/layer_norm_v4_apt.h` | Kernel dispatch |
| `op_host/layer_norm_v4_tiling.h` | Tiling data definitions |

## 7. Summary

Centered statistics, tree accumulation, and shape-based template selection address different numerical and performance constraints. SplitR extends this selection to small-A/large-R inputs while reusing the local Welford and normalization paths. Changes to reduction order and memory layout require precision and bounds regression on the resulting binary.

## References

- B. P. Welford, “Note on a Method for Calculating Corrected Sums of Squares and Products,” Technometrics, 4(3), 419–420, 1962.
- N. J. Higham, Accuracy and Stability of Numerical Algorithms, second edition.
- T. F. Chan et al., Updating Formulae and a Pairwise Algorithm for Computing Sample Variances, 1979.
