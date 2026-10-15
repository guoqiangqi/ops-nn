# GroupedQuantMaxV2 A5 validation

Run after the V2 run package and the torch extension have been installed:

```bash
source /home/h00944173/CANN/CANN0915/cann/set_env.sh
python quant/grouped_quant_max_v2/tests/st/accuracy_grouped_quant_max_v2.py \
  --output results/accuracy.json
msprof python quant/grouped_quant_max_v2/tests/st/benchmark_grouped_quant_max_v2.py \
  --case routed_dynamic_bf16 --implementation fused --output results/routed_dynamic_event.json
python quant/grouped_quant_max_v2/tests/st/summarize_msprof.py \
  ./profiler --output results/routed_dynamic_msprof.json
```

Run one `msprof` process per performance case. Each benchmark process warms up
once and then calls the selected implementation exactly 20 times. The summary
script requires exactly 20 matching V2 kernel rows and averages the fastest 10.
Keep each profiler directory and JSON result alongside the commit SHA.

The FP8 accuracy cases compare CPU FP64 golden, NPU small-op composition and
the fused operator. HIFLOAT8 `y` is currently recorded as bytes because PyTorch
exposes it as uint8; numerical HIFLOAT8 comparison needs a decoder. `amax` is
still compared against the CPU golden in that case.
