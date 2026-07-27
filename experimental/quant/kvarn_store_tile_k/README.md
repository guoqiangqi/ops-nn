# KvarnStoreTileKKernel

## Product support

| Product | Build target | Validation status |
| --- | --- | --- |
| Ascend 950PR / Ascend 950DT (Atlas A5, DAV_3510) | `ascend950` | Host and kernel UTs have been exercised on Ascend950 |

Other Ascend products are not supported by this contribution. The operator
definition and CMake files register and compile only for `ascend950`.

## Function description

`KvarnStoreTileKKernel` processes each fp16 K tile independently. The input
shape is `[N, D, 128]`, where `D` is either `128` or `256`, `N` is the number
of tiles, and the last dimension contains 128 values per row.

The implementation has three stages:

1. **Sinkhorn balancing.** It maintains column and row log-scale factors and
   iteratively updates them from row/column standard deviations. The best
   factors according to the row-plus-column imbalance score are retained.
2. **Per-row quantization.** For each balanced row, the minimum and maximum
   values determine an affine quantizer:

   ```text
   scale = max((hi - lo) / (2^bits - 1), 1e-10)
   q = clamp(round((balanced - lo) / scale), 0, 2^bits - 1)
   ```

3. **Bit packing.** Quantized values are packed consecutively into `uint8`
   elements. Two-bit quantization packs four values per byte; four-bit
   quantization packs two values per byte.

The D=128 and D=256 implementations are selected by the operator TilingKey.
The public ACLNN interface remains the same for both widths.

The outputs correspond to the following reconstruction relationship, with
broadcasting over the row and last dimensions:

```text
balanced = input / column_factor / row_factor
input ~= (q * s_col_k + zp_k) * s_row_k
```

## Parameter description

The following table follows the parameter order in the operator definition
file [`kvarn_store_tile_k_kernel_def.cpp`](op_host/kvarn_store_tile_k_kernel_def.cpp).

| Parameter | Input/output/attribute | Description | Dtype | Format | Shape or constraint |
| --- | --- | --- | --- | --- | --- |
| `k_tile_rotated` | Input | K tile data to balance, quantize, and pack | `FLOAT16` | `ND` | `[N, D, 128]`, `D` is `128` or `256` |
| `q_packed` | Output | Packed quantized codes | `UINT8` | `ND` | `[N, D, 32]` for `bits=2`; `[N, D, 64]` for `bits=4` |
| `s_col_k` | Output | Per-row affine quantization scale | `FLOAT16` | `ND` | `[N, D]` |
| `zp_k` | Output | Per-row affine quantization offset | `FLOAT16` | `ND` | `[N, D]` |
| `s_row_k` | Output | Column-side balancing factor | `FLOAT16` | `ND` | `[N, 128]` |
| `bits` | Required attribute | Number of bits per quantized value | `INT64` | N/A | `2` or `4` |
| `sinkhorn_iters` | Required attribute | Number of balancing iterations | `INT64` | N/A | Non-negative; must fit the int32 tiling field |

The operator definition requests contiguous input handling through
`AutoContiguous()`. Callers should provide contiguous `FLOAT16` `ND` input.

## Constraints

- `N` must be positive for execution and must not exceed `INT32_MAX` in the
  tiling path. Dynamic `N` is retained by InferShape and must be resolved to a
  positive value before execution.
- The input shape must be exactly `[N, D, 128]`, with `D` equal to `128` or
  `256`.
- `bits` must be exactly `2` or `4`.
- `sinkhorn_iters` must be non-negative and no greater than `INT32_MAX`.
- The output tensors must use the shapes and dtypes described above.
- Graph-mode support, TorchNPU registration, and `torch.compile` support are
  not claimed by this contribution.

## Invocation

The parent `ops-nn` build generates the ACLNN `op_api` header and implementation
from the operator definition; generated `op_api` files are not checked in.
From an `ops-nn` checkout with CANN configured, the generated API can be built
with:

```bash
source /path/to/cann/set_env.sh
bash build.sh --experimental --soc=ascend950 \
    --ops=kvarn_store_tile_k_kernel -u --opapi -j8 -O2
```

The checked-in AscendC kernel-UT entry point is
[`test_kvarn_store_tile_k_kernel.cpp`](tests/ut/op_kernel/test_kvarn_store_tile_k_kernel.cpp).
It covers both TilingKey-selected widths, both bit widths, and a multi-tile
Sinkhorn case. The independent NumPy reference in
[`tests/assets/golden.py`](tests/assets/golden.py) provides expected-value
calculations for local checks. General ACLNN build and invocation guidance is
available in the [ops-nn invocation guide](https://gitcode.com/cann/ops-nn/blob/master/docs/zh/invocation/quick_op_invocation.md).

## Validation status

- Host InferShape and tiling UT sources cover D=128 and D=256, tile counts
  `1`, `64`, and `65`, both bit widths, zero/one Sinkhorn iterations, dynamic
  tile count, TilingKey selection, and invalid shapes and attributes.
- The kernel UT checks both TilingKey-selected implementations, both bit
  widths, deterministic nonzero execution, output writes, and a multi-tile
  Sinkhorn case. It is a launch smoke test rather than a numerical correctness
  test.
- The NumPy reference in [`tests/assets/golden.py`](tests/assets/golden.py)
  was cross-checked against the KVarN PyTorch reference algorithm for both bit
  widths and Sinkhorn iteration counts `0`, `1`, and `16`.

## References

- [KVarN tile-store reference](https://github.com/huawei-csl/KVarN/blob/main/vllm/v1/attention/ops/kvarn_store.py)
- [KVarN Sinkhorn reference](https://github.com/huawei-csl/KVarN/blob/main/vllm/model_executor/layers/quantization/kvarn/sinkhorn.py)
- [Independent NumPy reference](tests/assets/golden.py)
