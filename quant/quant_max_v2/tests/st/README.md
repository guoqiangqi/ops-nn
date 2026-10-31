# QuantMaxV2 A5 validation

Run after the V2 run package and the torch extension have been installed:
The HIFLOAT8 CPU golden requires `en-dtypes` in the test Python environment.

```bash
source /home/h00944173/CANN/CANN0915/cann/set_env.sh
python quant/quant_max_v2/tests/st/accuracy_quant_max_v2.py \
  --output results/accuracy.json
msprof python quant/quant_max_v2/tests/st/benchmark_quant_max_v2.py \
  --case routed_dynamic_bf16 --implementation fused --output results/routed_dynamic_event.json
msprof python quant/quant_max_v2/tests/st/benchmark_quant_max_v2.py \
  --case routed_dynamic_bf16 --implementation fused --dst-type 34 \
  --output results/routed_dynamic_hifloat8_event.json
python quant/quant_max_v2/tests/st/summarize_msprof.py \
  ./profiler --output results/routed_dynamic_msprof.json
```

Run one `msprof` process per performance case. The event benchmark calls the
selected implementation exactly 20 times. The cache-controlled msprof benchmark
uses 10 warmup calls plus 20 measured calls; its summary discards the first 10
matching V2 kernel rows and averages the fastest 10 of the remaining 20. Keep
each profiler directory and JSON result alongside the commit SHA.
HIFLOAT8 supports fused-only profiling because native PyTorch lacks the matching
HIFLOAT8 small-op cast; no HIFLOAT8 speedup is reported without that baseline.

The FP8 accuracy cases compare CPU FP64 golden, NPU small-op composition and
the fused operator. For HIFLOAT8, `en-dtypes` casts and decodes the CPU/NPU
small-op results and the fused raw output bytes. Both numeric errors and exact
bit equality rates are recorded.

# msprof 性能测试（A5）

性能入口 `benchmark_quant_max_v2_msprof.py` 支持动态/静态、Per-Tensor/48组四种场景。默认在 `BF16 [8192,2048] → HIFLOAT8` 上运行；先执行10次频率/JIT预热，再执行20次正式调用。每次调用前先运行参考 MHC 脚本的矩阵乘和大张量归约以冲刷 L2，随后复制刷新 `x` 并紧接目标算子，使输入 `x` 成为热缓存数据。脚本不使用管理权限手动锁定频率；连续预热旨在帮助设备升频并趋稳，实际频率未读取。

示例（每个 case 单独启动一次 msprof）：

```bash
msprof op --output=/home/h00944173/test_grouped_quant_max_v2/perf/shared_dynamic \
  --kernel-name=QuantMaxV2 --aic-metrics=Default \
  python benchmark_quant_max_v2_msprof.py --case shared_dynamic_bf16 --device 5
python summarize_msprof.py /home/h00944173/test_grouped_quant_max_v2/perf/shared_dynamic \
  --output /home/h00944173/test_grouped_quant_max_v2/perf/shared_dynamic/summary.json \
  --warmup-calls 10 --repeat 20
```

`op_summary_*.csv` 中会有30条目标任务记录。`summarize_msprof.py` 严格核对前10条预热和后20条正式调用，丢弃预热，只对正式20次的 `Task Duration(us)` 取最快10次平均；不要把预热行纳入性能值。脚本打印的 `FREQUENCY_WARMUP` 表示通过算子负载升频/稳频，不代表读取或设置了硬件锁频值。L2 冲刷缓冲约600 MiB，执行场景时需确保设备显存有余量。
