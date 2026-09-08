# l2norm_gated (RMS/LayerNorm with Gated Weight)

Migrates the Triton operator `vllm_ascend/ops/triton/layernorm_gated.py`'s `layer_norm_fwd_npu`
to an AscendC single-operator implementation, referencing `x_ops/src/attention/x_chunk_gated_delta_rule/op_kernel/
x_chunk_gated_delta_rule_l2norm.h` for the GM→UB→GM pipeline and multi-core row-wise tiling approach.

> The `l2norm_gated/` directory is **newly added**; no existing operator source was modified.
> Torch bindings for this operator live under `torch_extension/cann_ops_nn/`.

## Semantics (aligned with Triton)

Inputs: `x` (flattened to 2D `[M, N]`), `weight [N]`, optional `bias [N]`, optional gate `z [M, N]`;
Output: `y [M, N]` (same dtype as `x`). Attributes: `eps`, `group_size` (default `-1`=N, single group),
`norm_before_gate` (default `False`=pre-gate), `is_rms_norm` (default `True`).

```
gate = z * sigmoid(z)
# pre-gate(normBeforeGate=False, default): first x <- x*gate, then normalize
# post-gate(normBeforeGate=True): normalize+weight first, then y <- y*gate
RMSNorm : rstd = 1/sqrt( sum(x²)/groupSize + eps );  x_hat = x * rstd
LayerNorm: mean = sum(x)/groupSize; var = sum((x-mean)²)/groupSize; x_hat = (x-mean)/sqrt(var+eps)
y = x_hat * weight (+ bias)
```
> Note: Although the operator is named l2norm_gated (inherited from the reference implementation's
> code structure), it numerically performs RMS/LayerNorm (var = sum/N + eps), not the reference
> implementation's L2 normalization (without dividing by N). This is to align with the Triton golden.

## Directory Structure

```
l2norm_gated/
├── CMakeLists.txt
├── examples/
│   └── test_aclnn_l2norm_gated.cpp # ACLNN example + CPU golden
├── op_host/
│   ├── l2norm_gated_def.cpp        # OpDef + OP_ADD
│   ├── l2norm_gated_infershape.cpp # InferShape/DataType (y same as x)
│   ├── l2norm_gated_tiling.h
│   └── l2norm_gated_tiling.cpp     # Row-tiling tileRows derivation, SetBlockDim, memcpy_s
├── op_kernel/
│   ├── l2norm_gated_utils.h
│   ├── l2norm_gated_tiling_data.h
│   ├── l2norm_gated.h              # L2normGated<lowType> class (core pipeline)
│   └── l2norm_gated.cpp            # extern "C" __global__ __aicore__ entry (AIV_ONLY)
└── tests/
    ├── test_functional.py          # Functional verification
    └── test_torch.py               # Torch extension accuracy / API tests
```

Torch bindings (not in this directory):
- `torch_extension/cann_ops_nn/csrc/norm/l2norm_gated.cpp`
- `torch_extension/cann_ops_nn/ops/norm/l2norm_gated/l2norm_gated.py`
- `torch_extension/cann_ops_nn/ops/norm/l2norm_gated/graph_convert_l2norm_gated.py`
- `torch_extension/cann_ops_nn/ops/norm/l2norm_gated/__init__.py`

## Key AscendC Usage (aligned with codebase kernels)

- In-row reduction: `ReduceSum<float, Pattern::Reduce::AR, true>(rstd, xSq, {numRows, groupSize}, true)`
- rstd/mean broadcast back to 2D across columns: `BroadCast<float, DIM_NUM=2, 1>(dst, src, {R,W}, {R,1})` (expand last dim)
- weight broadcast across rows: `BroadCast<float, DIM_NUM=2, 0>(dst, src, {R,W}, {1,W})` (expand first dim)
- rsqrt: `Rsqrt` + `Mul` (optimization plan 3: replaced `Sqrt`+`Div` with `Rsqrt`+`Mul`, multiplication is faster than division)
- Gate: `Silu` single-instruction fusion (optimization plan 3: replaced `Sigmoid`+`Mul` with `Silu` API, reducing VEC instruction count)
- Cast: bf16/fp16→fp32 uses `CAST_NONE`; fp32→bf16 uses `CAST_RINT`; fp32→fp16 uses `CAST_NONE`

## Constraints and Limitations

- `group_size` must divide `N` and be a multiple of 16 (typical hidden_size values satisfy this).
- The last dimension of inputs `x/weight/z/bias` must be contiguous (adapter already calls `.contiguous()`).
- dtype supports bf16/fp16 only; fp32 is not supported (D6).
- Multi-core row-wise tiling, pure vector (`KERNEL_TYPE_AIV_ONLY`).

## Build and Run

Prerequisites: CANN `setenv.bash` sourced, `torch` / `torch_npu` installed, NPU visible.

```bash
cd <ops-nn-root>
bash build.sh -n l2norm_gated -c ascend910b           # Build CANN operator library (produces kernel .o + REG_INFO)
bash build.sh --torch_extension --ops=l2norm_gated    # Build torch extension wheel
cd norm/l2norm_gated/tests
python3 test_functional.py                            # Functional verification
python3 test_torch.py                                 # Torch extension tests
```
