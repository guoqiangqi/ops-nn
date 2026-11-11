# GroupedQuantMaxV2 A5 validation

Run after the V2 run package and the torch extension have been installed:
The HIFLOAT8 CPU golden requires `en-dtypes` in the test Python environment.

```bash
source /home/h00944173/CANN/CANN0915/cann/set_env.sh
python quant/grouped_quant_max_v2/tests/st/accuracy_grouped_quant_max_v2.py \
  --output results/accuracy.json
msprof python quant/grouped_quant_max_v2/tests/st/benchmark_grouped_quant_max_v2.py \
  --case routed_dynamic_bf16 --implementation fused --output results/routed_dynamic_event.json
msprof python quant/grouped_quant_max_v2/tests/st/benchmark_grouped_quant_max_v2.py \
  --case routed_dynamic_bf16 --implementation fused --dst-type 34 \
  --output results/routed_dynamic_hifloat8_event.json
python quant/grouped_quant_max_v2/tests/st/summarize_msprof.py \
  ./profiler --output results/routed_dynamic_msprof.json
```

Run one `msprof` process per performance case. Each benchmark process calls
the selected implementation exactly 20 times. The summary
script requires exactly 20 matching V2 kernel rows and averages the fastest 10.
Keep each profiler directory and JSON result alongside the commit SHA.
HIFLOAT8 supports fused-only profiling because native PyTorch lacks the matching
HIFLOAT8 small-op cast; no HIFLOAT8 speedup is reported without that baseline.

The FP8 accuracy cases compare CPU FP64 golden, NPU small-op composition and
the fused operator. For HIFLOAT8, `en-dtypes` casts and decodes the CPU/NPU
small-op results and the fused raw output bytes. Both numeric errors and exact
bit equality rates are recorded.
