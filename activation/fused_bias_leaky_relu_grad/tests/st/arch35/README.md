# Static tiling regression

The flat SIMT kernels must read tiling through
`GET_TILING_DATA_PTR_WITH_STRUCT` inside the VF. Static compilation embeds
tiling values in the kernel and need not supply a valid GM tiling pointer.
Dynamic compilation continues to read the runtime GM tiling buffer.

The CSV covers both flat kernels, rank 4 and rank 8, broadcasting either input,
general indexing with three or four varying slabs, a partial final block, the
SIMD fallback, and the three original large failing shapes. The golden plugin
uses float32 intermediates for the existing operator formula.

From an ops-test-kit checkout with the rebuilt Ascend 950 package installed:

```bash
python -m ttk geir \
  -i "$OPS_NN_ROOT/activation/fused_bias_leaky_relu_grad/tests/st/arch35/ttk_fused_bias_leaky_relu_grad_static_tiling.csv" \
  --plugin "$OPS_NN_ROOT/activation/fused_bias_leaky_relu_grad/tests/assets/golden.py" \
  --provider torch --compare cross_check --dl=1 --seed 42 --pc 1 \
  -c -b false -o static-online.csv

python -m ttk geir \
  -i "$OPS_NN_ROOT/activation/fused_bias_leaky_relu_grad/tests/st/arch35/ttk_fused_bias_leaky_relu_grad_static_tiling.csv" \
  --plugin "$OPS_NN_ROOT/activation/fused_bias_leaky_relu_grad/tests/assets/golden.py" \
  --provider torch --compare cross_check --dl=1 --seed 42 --pc 1 \
  -d -b release -o static-and-dynamic-release.csv
```

Set `OPS_NN_ROOT` to this repository and configure the Torch reference endpoint
in TTK. The second command exercises both static and dynamic graph modes.
