# DynamicQuantUpdateScatter Ascend 950 Design

## 1. Overview

The Ascend 950 implementation replaces the incompatible high-level vector copy with a native DAV_3510 RegBase
kernel. One general two-pass strategy covers FP16 and BF16 updates, INT32 and INT64 indices, optional smooth scales,
rank-1/rank-2 indices, multiple update rows, merged quantization subrows, and last dimensions larger than UB.

The closest implementation references are:

- `quant/dynamic_quant/op_kernel/arch35/dynamic_quant_regbase_full_load.h` for FP32 dynamic-quant reduction and the
  FP32-to-INT8 RegBase cast chain.
- `index/quant_update_scatter/op_kernel/arch35/quant_update_scatter_regbase.h` for scatter-side RegBase staging and
  INT8 packed stores.

## 2. Logical Layout

For an inner scatter axis, host tiling merges the tensors into:

```text
var:       [Bv, H, A, Q, D]
var_scale: [Bv, H, A, Q, 1]
updates:   [Bu, H, U, Q, D]
```

Where:

- `H` is the product of dimensions between dimension 0 and `axis`.
- `A` is the destination scatter-axis size.
- `U` is the update scatter-axis size.
- `D` is the original last dimension and the dynamic-quant row length.
- `Q` is the product of dimensions between `axis` and the original last dimension.

The merged INT8 tail is `Q * D` and must be 32-byte aligned. `D` itself can be non-aligned because exact-byte
`DataCopyPad` and RegBase tail masks are used.

## 3. Scatter Mapping

For a logical update group `(b, h, u)` and quant subrow `q`:

```text
rank-1 indices:
  output_batch = b
  output_axis = indices[b] + u

rank-2 indices:
  output_batch = indices[b, 0]
  output_axis = indices[b, 1] + u

output row = var[output_batch, h, output_axis, q, :]
scale row = var_scale[output_batch, h, output_axis, q, 0]
```

The host splits complete `(b, h, u)` groups across cores. All `Q` subrows of one group remain on the same core. This
keeps ownership of a merged 32-byte output tail coherent when an individual `D` subrow is not block aligned.

## 4. Host Tiling

Host validation checks shape products with signed 64-bit overflow protection, dtype combinations, index rank,
optional smooth shape, update/var relations, scale shape, and merged-tail alignment.

Core split:

```text
total_groups = Bu * H * U
groups_per_core = ceil_div(total_groups, available_aiv_cores)
used_cores = ceil_div(total_groups, groups_per_core)
```

UB tile sizing reserves 16 KiB for scalar state and framework overhead. Per tile, the kernel allocates:

- one FP16/BF16 updates queue;
- one optional FP16/BF16 smooth queue;
- one INT8 output queue;
- one 32-byte FP32 scalar buffer.

The tile length is vector aligned, capped by `D`, and derived from the actual platform UB size.

## 5. Kernel Pipeline

Each core loops over its groups and their `Q` subrows.

### 5.1 Pass 1: absolute maximum

For every `D` tile:

1. Copy `updates` and optional `smooth_scales` from GM to UB with exact-byte `DataCopyPad`.
2. Load packed FP16/BF16 values into RegBase registers and cast to FP32.
3. Apply smooth multiplication when present.
4. Compute absolute values and merge the vector maximum into a scalar-buffer partial maximum.

Inactive tail lanes are zeroed by the cast/compute mask. The all-lane maximum merge is therefore neutral for an
absolute maximum. A `VEC_STORE -> VEC_LOAD` local memory barrier protects scalar-buffer reuse between tiles.

### 5.2 Scale calculation

After all tiles:

```text
scale = amax / 127
multiplier = 127 / max(amax, 1e-12)
```

The scale is written to `var_scale`. Vector-to-MTE3 and MTE3-to-vector events protect the shared scalar buffer.

### 5.3 Pass 2: quantization

The input tiles are loaded again. FP32 values are multiplied by `multiplier`, rounded to nearest even through the
same FP32 -> INT16 -> FP16 -> INT8 cast sequence used by the existing dynamic-quant RegBase implementation, packed,
and copied to the scatter destination.

The two-pass approach avoids a D-sized workspace and supports a D larger than UB.

## 6. In-Place Behavior

The existing operator ABI exposes two outputs with the same names as input `var` and `var_scale`. As in the A2
kernel, the device implementation writes the input buffers directly; TTK uses `output_inplace_indexes=(0, 1)`.
`varOut` and `varScaleOut` remain ABI parameters but are not separate storage targets.

## 7. Numerical Behavior

- Smooth multiplication, reduction, scale, and quantization multiplication use FP32.
- `amax` and output scale are FP32.
- An all-zero row stores scale 0 and INT8 zeros.
- The INT8 result permits a one-unit comparison tolerance in ST to account for device division/rounding boundaries.
- Overlapping scatter destinations are excluded because write order is undefined across cores.

## 8. Build Routing

- Existing A2/Kirin kernel sources remain at `op_kernel/`.
- Ascend 950 uses `op_kernel/arch35/dynamic_quant_update_scatter.cpp`.
- `op_kernel/CMakeLists.txt` selects the source by compute unit and disables automatic synchronization for the native
  RegBase kernel.
- The existing shared tiling registration dispatches Ascend 950 to
  `dynamic_quant_update_scatter_tiling_arch35.cpp` using the compile-info RegBase flag.

## 9. Verification Strategy

Host UT covers dtype/index combinations, optional smooth, `U > 1`, `Q > 1`, non-aligned `D` with aligned merged
tail, large-D UB splitting, and invalid shape/alignment paths. Device ST uses unique valid indices and covers all-zero
rows separately. Release claims require a clean package installation and source/object freshness evidence.
