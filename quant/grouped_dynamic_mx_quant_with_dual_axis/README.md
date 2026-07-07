# GroupedDynamicMxQuantWithDualAxis

`GroupedDynamicMxQuantWithDualAxis` is a fused MXFP8 quantization operator for MoE training.

One operator call performs dual-axis quantization:

```text
y1_out, mxscale1_out: axis -1 quantization
y2_out, mxscale2_out: axis -2 quantization
```

Supported scope:

```text
x: 2D FLOAT16/BFLOAT16 ND tensor, shape [m, n]
group_index: 1D INT64 ND tensor, cumulative group end indices, shape [g]
y1_out/y2_out: FLOAT8_E4M3FN or FLOAT8_E5M2, shape [m, n]
mxscale1_out: FLOAT8_E8M0, shape [m, n / 64, 2]
mxscale2_out: FLOAT8_E8M0, shape [floor(m / 64) + g, n, 2]
round_mode: 0, rint only
scale_alg: 1 only
max_dtype_value: 0.0 only
n: 64 aligned
```

When `scale_alg` is 1, each 32-element block computes an FP32 scale from the block absolute maximum and target FP8 range, rounds that scale up to an E8M0 power-of-two scale, and quantizes elements with the reciprocal of that scale.
