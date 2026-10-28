# ops-nn packaged MACaQ: submitted-operator benchmark

**External baseline: native CANN activation quantization + matmul.**
It calls `npu_dynamic_mx_quant` followed by `npu_quant_matmul` for dense
workloads, or native `npu_grouped_matmul` for grouped workloads. MACaQ is
the contribution under evaluation: our fused operators additionally apply
channel scaling and block-32 Hadamard rotation. These are different
algorithms; this compares their operator costs at the same shapes, not
identical numerical functions or model-level accuracy. Our own split MACaQ
kernels are fusion ablations, not independent existing implementations.

Measured on Ascend 950 using CANN 9.3.0 weekly.20261021.01
(V100R001C13B023), PyTorch 2.9.0, torch_npu 2.9.0.post2 and TileLang 0.1.15.
Configurations are split across two cards of the same device model. All
four implementations for any one configuration run on the same card;
ratios are paired within that configuration. The benchmark pins the submitted ops-nn `09ed381118aeab506fb7219daf85f3d20b6d50ef`
and ops-tilelang `b7d8b14c1e14f2412e4a37ccecde85e6284d0349` sources.
The installed ops-nn extension was verified byte-for-byte against its validated
wheel (SHA256 `06058f56e8688cc6d4d5c89c4e146f4d9cd15e20872be399ae6d1298d23fb08a`).
The wheel was built with CANN 9.1.0 and passed these comparisons under the
shared CANN 9.3 runtime. This does not replace supported-stack CI validation.

The implementations use the same deterministic synthetic fixtures for each
configuration, and each is checked against the CPU reference for its own
algorithm, with BF16 `rtol=atol=1/128`. The earlier profiling sweep passed
384 full-output checks including an auxiliary unfused PyTorch MACaQ path.
The repeated elapsed-time sweep passed 576 full-output checks: three arms
times 96 configurations times two distinct activation buffers. The two
buffers contain identical deterministic values. Dense runs cover M=16,
128 and 4096 for all 24
supported (K,N) pairs. Grouped runs use four experts and one ops-nn alignment
unit per expert, matching the existing sweep.

- **Native CANN quant + matmul**, the external baseline, omits the MACaQ
  transform. The CSV calls this `ascendc_plain`.
- **ops-nn** calls the actual packaged `torch.ops.ascend_ops_nn` dense or
  grouped operator, including its internal per-call preparation.
- **TileLang** calls the submitted public dense or grouped wrapper with its
  default schedule. Normalized diagonals and
  paired weight scales are prepared once outside the measured call.

**Primary metric: repeated elapsed public-API time.** Each of 15 trials
times a bracket of 20 calls between device synchronizations, alternating
the two activation buffers. Arm order rotates every trial. All arms receive
20 warmups before the trial sequence; compilation and fixture preparation
are excluded. There is no explicit cache flush. Reported values are medians
of the 15 per-call trial means; whiskers show the trial range. These bracket
means measure repeated eager execution, not single-request latency, graph
replay or whole-model throughput.

**All three arms allocate their output inside each elapsed-time call.**
Internal intermediate allocations also count. Static packed weights and
layout views are prepared outside calls. Preparation follows each public
API: ops-nn's internal diagonal preparation remains included; TileLang's
normalized diagonal and scale layout are prepared once. This compares
actual public interfaces, not preparation-free kernel cores. No claim of
the fastest possible implementation or an all-shape speedup is made.

The auxiliary CSV retains `ascendc_staged`: BF16 scaling and five
BF16-rounded Hadamard butterfly stages in unfused PyTorch tensor operations,
followed by native quantization/matmul. It is a MACaQ reference/ablation,
not an independent existing baseline, and is excluded from primary speedups.

The secondary plot and device columns report the **sum of msprof kernel durations
per invocation**, excluding the profiler cache-flush kernel. Each of five
samples has five warmups, 30 profiled calls, and a 16 MiB cache flush before
each call. Execution order rotates by sample. Values are the median of the
five sample means; plot whiskers show the sample range. This is device work,
not end-to-end latency or a model-throughput measurement. Compilation and
fixture preparation are excluded. The op/baseline calls retain their normal
internal allocations; in this earlier profiling sweep, outputs for both
submitted operators are preallocated. This allocation contract differs
from the primary elapsed sweep and the metrics must not be conflated.

The auxiliary CSV also retains five separately measured synchronized full-call wall
times for every implementation and configuration. These include host launch,
internal allocation and synchronization overhead, without the profiling
cache flush. These five-call measurements remain auxiliary raw evidence and
do not drive the primary elapsed comparison. Ratios greater than 1 favor
the MACaQ operator for the stated metric. Geometric means weight the 24 shapes equally within each group;
win counts describe sample medians, not statistical significance.


![ops-nn packaged MACaQ elapsed API time compared with native CANN](macaq-ops-nn-comparison.png)

Against the independent native CANN quantization + matmul baseline, the submitted MACaQ operator has lower median repeated elapsed API time in **0/96** configurations and lower profiled device work in **0/96**. MACaQ additionally computes scaling and Hadamard rotation. The native baseline uses less profiled device work in every case. These results do not support an all-shape speedup claim.

| Workload | Vendor / MACaQ elapsed (geomean) | Elapsed wins | Elapsed ratio range | Vendor / MACaQ device work (geomean) | Device wins |
|---|---:|---:|---:|---:|---:|
| Dense M=16 | 0.54x | 0/24 | 0.50–0.66x | 0.35x | 0/24 |
| Dense M=128 | 0.54x | 0/24 | 0.49–0.64x | 0.39x | 0/24 |
| Dense M=4096 | 0.66x | 0/24 | 0.47–0.86x | 0.63x | 0/24 |
| Grouped E=4 (M varies) | 0.59x | 0/24 | 0.52–0.65x | 0.52x | 0/24 |

[All repeated elapsed trials](macaq-vendor-latency-samples.csv) · [Earlier profiles and auxiliary MACaQ samples](macaq-submitted-samples.csv).

## Secondary device-work comparison

![ops-nn packaged MACaQ profiled device work compared with native CANN](macaq-ops-nn-comparison-device.png)

### Dense M=16

Repeated elapsed public-API time in µs/call (median of 15 trials of 20 calls; all outputs allocated inside call):

| K | N | M | Native vendor quant + matmul | MACaQ operator | Vendor / MACaQ |
|---:|---:|---:|---:|---:|---:|
| 512 | 2048 | 16 | 35.89 | 64.95 | 0.55x |
| 768 | 2560 | 16 | 33.54 | 60.20 | 0.56x |
| 1280 | 4096 | 16 | 33.87 | 62.31 | 0.54x |
| 1536 | 2048 | 16 | 33.07 | 61.46 | 0.54x |
| 2048 | 1024 | 16 | 28.71 | 56.29 | 0.51x |
| 2048 | 3072 | 16 | 28.13 | 55.22 | 0.51x |
| 2048 | 4096 | 16 | 28.54 | 57.34 | 0.50x |
| 2048 | 6144 | 16 | 28.55 | 56.30 | 0.51x |
| 2048 | 7168 | 16 | 33.80 | 62.11 | 0.54x |
| 2048 | 8192 | 16 | 34.92 | 65.64 | 0.53x |
| 2048 | 12288 | 16 | 34.42 | 66.53 | 0.52x |
| 2560 | 1280 | 16 | 34.76 | 64.14 | 0.54x |
| 3072 | 7168 | 16 | 36.10 | 65.76 | 0.55x |
| 4096 | 2560 | 16 | 33.73 | 63.39 | 0.53x |
| 4096 | 4096 | 16 | 34.70 | 64.74 | 0.54x |
| 4096 | 24576 | 16 | 34.11 | 62.13 | 0.55x |
| 5120 | 34816 | 16 | 38.05 | 58.09 | 0.66x |
| 6144 | 2048 | 16 | 35.22 | 63.12 | 0.56x |
| 6144 | 4096 | 16 | 35.48 | 63.48 | 0.56x |
| 7168 | 4096 | 16 | 35.14 | 64.12 | 0.55x |
| 7168 | 6144 | 16 | 35.06 | 64.51 | 0.54x |
| 8192 | 4096 | 16 | 34.10 | 64.13 | 0.53x |
| 12288 | 4096 | 16 | 34.67 | 62.72 | 0.55x |
| 17408 | 5120 | 16 | 34.67 | 58.20 | 0.60x |

Secondary profiled device work in µs (sum of kernel durations; submitted outputs preallocated):

| K | N | M | Native vendor quant + matmul | MACaQ operator | Vendor / MACaQ |
|---:|---:|---:|---:|---:|---:|
| 512 | 2048 | 16 | 6.08 | 19.94 | 0.30x |
| 768 | 2560 | 16 | 6.70 | 20.85 | 0.32x |
| 1280 | 4096 | 16 | 7.16 | 21.32 | 0.34x |
| 1536 | 2048 | 16 | 6.73 | 21.71 | 0.31x |
| 2048 | 1024 | 16 | 6.21 | 22.02 | 0.28x |
| 2048 | 3072 | 16 | 6.77 | 22.24 | 0.30x |
| 2048 | 4096 | 16 | 6.96 | 22.54 | 0.31x |
| 2048 | 6144 | 16 | 7.41 | 22.93 | 0.32x |
| 2048 | 7168 | 16 | 7.83 | 23.01 | 0.34x |
| 2048 | 8192 | 16 | 9.28 | 23.05 | 0.40x |
| 2048 | 12288 | 16 | 8.76 | 24.93 | 0.35x |
| 2560 | 1280 | 16 | 6.17 | 22.41 | 0.28x |
| 3072 | 7168 | 16 | 8.17 | 24.25 | 0.34x |
| 4096 | 2560 | 16 | 7.54 | 24.65 | 0.31x |
| 4096 | 4096 | 16 | 9.27 | 24.96 | 0.37x |
| 4096 | 24576 | 16 | 26.07 | 39.69 | 0.66x |
| 5120 | 34816 | 16 | 30.78 | 55.95 | 0.55x |
| 6144 | 2048 | 16 | 7.74 | 26.62 | 0.29x |
| 6144 | 4096 | 16 | 8.92 | 26.62 | 0.34x |
| 7168 | 4096 | 16 | 8.68 | 27.42 | 0.32x |
| 7168 | 6144 | 16 | 10.09 | 28.04 | 0.36x |
| 8192 | 4096 | 16 | 10.58 | 29.62 | 0.36x |
| 12288 | 4096 | 16 | 12.89 | 33.97 | 0.38x |
| 17408 | 5120 | 16 | 15.66 | 36.66 | 0.43x |

### Dense M=128

Repeated elapsed public-API time in µs/call (median of 15 trials of 20 calls; all outputs allocated inside call):

| K | N | M | Native vendor quant + matmul | MACaQ operator | Vendor / MACaQ |
|---:|---:|---:|---:|---:|---:|
| 512 | 2048 | 128 | 34.30 | 61.99 | 0.55x |
| 768 | 2560 | 128 | 34.03 | 61.21 | 0.56x |
| 1280 | 4096 | 128 | 33.56 | 61.85 | 0.54x |
| 1536 | 2048 | 128 | 33.85 | 61.45 | 0.55x |
| 2048 | 1024 | 128 | 28.89 | 56.35 | 0.51x |
| 2048 | 3072 | 128 | 28.68 | 56.83 | 0.50x |
| 2048 | 4096 | 128 | 28.88 | 56.37 | 0.51x |
| 2048 | 6144 | 128 | 28.52 | 56.86 | 0.50x |
| 2048 | 7168 | 128 | 32.91 | 60.97 | 0.54x |
| 2048 | 8192 | 128 | 34.89 | 66.20 | 0.53x |
| 2048 | 12288 | 128 | 34.47 | 65.06 | 0.53x |
| 2560 | 1280 | 128 | 29.02 | 58.91 | 0.49x |
| 3072 | 7168 | 128 | 34.55 | 64.09 | 0.54x |
| 4096 | 2560 | 128 | 34.88 | 65.35 | 0.53x |
| 4096 | 4096 | 128 | 34.36 | 65.06 | 0.53x |
| 4096 | 24576 | 128 | 31.77 | 59.25 | 0.54x |
| 5120 | 34816 | 128 | 43.33 | 72.63 | 0.60x |
| 6144 | 2048 | 128 | 33.82 | 63.13 | 0.54x |
| 6144 | 4096 | 128 | 36.21 | 65.47 | 0.55x |
| 7168 | 4096 | 128 | 34.34 | 63.19 | 0.54x |
| 7168 | 6144 | 128 | 34.18 | 63.51 | 0.54x |
| 8192 | 4096 | 128 | 34.41 | 64.09 | 0.54x |
| 12288 | 4096 | 128 | 35.56 | 61.96 | 0.57x |
| 17408 | 5120 | 128 | 36.10 | 56.56 | 0.64x |

Secondary profiled device work in µs (sum of kernel durations; submitted outputs preallocated):

| K | N | M | Native vendor quant + matmul | MACaQ operator | Vendor / MACaQ |
|---:|---:|---:|---:|---:|---:|
| 512 | 2048 | 128 | 5.75 | 21.59 | 0.27x |
| 768 | 2560 | 128 | 6.75 | 22.10 | 0.31x |
| 1280 | 4096 | 128 | 8.36 | 22.84 | 0.37x |
| 1536 | 2048 | 128 | 7.53 | 23.37 | 0.32x |
| 2048 | 1024 | 128 | 6.63 | 24.04 | 0.28x |
| 2048 | 3072 | 128 | 8.28 | 24.66 | 0.34x |
| 2048 | 4096 | 128 | 8.11 | 24.66 | 0.33x |
| 2048 | 6144 | 128 | 9.10 | 25.23 | 0.36x |
| 2048 | 7168 | 128 | 9.46 | 25.12 | 0.38x |
| 2048 | 8192 | 128 | 11.15 | 25.26 | 0.44x |
| 2048 | 12288 | 128 | 10.51 | 28.41 | 0.37x |
| 2560 | 1280 | 128 | 7.26 | 24.19 | 0.30x |
| 3072 | 7168 | 128 | 10.64 | 26.73 | 0.40x |
| 4096 | 2560 | 128 | 11.78 | 27.58 | 0.43x |
| 4096 | 4096 | 128 | 11.84 | 27.81 | 0.43x |
| 4096 | 24576 | 128 | 28.21 | 46.14 | 0.61x |
| 5120 | 34816 | 128 | 38.17 | 68.70 | 0.56x |
| 6144 | 2048 | 128 | 10.55 | 30.43 | 0.35x |
| 6144 | 4096 | 128 | 12.45 | 30.60 | 0.41x |
| 7168 | 4096 | 128 | 12.85 | 32.33 | 0.40x |
| 7168 | 6144 | 128 | 14.07 | 33.25 | 0.42x |
| 8192 | 4096 | 128 | 15.30 | 34.36 | 0.45x |
| 12288 | 4096 | 128 | 20.74 | 40.79 | 0.51x |
| 17408 | 5120 | 128 | 24.09 | 51.84 | 0.46x |

### Dense M=4096

Repeated elapsed public-API time in µs/call (median of 15 trials of 20 calls; all outputs allocated inside call):

| K | N | M | Native vendor quant + matmul | MACaQ operator | Vendor / MACaQ |
|---:|---:|---:|---:|---:|---:|
| 512 | 2048 | 4096 | 34.35 | 59.89 | 0.57x |
| 768 | 2560 | 4096 | 34.61 | 61.68 | 0.56x |
| 1280 | 4096 | 4096 | 37.38 | 63.91 | 0.58x |
| 1536 | 2048 | 4096 | 35.05 | 62.73 | 0.56x |
| 2048 | 1024 | 4096 | 28.96 | 57.89 | 0.50x |
| 2048 | 3072 | 4096 | 44.77 | 77.30 | 0.58x |
| 2048 | 4096 | 4096 | 53.32 | 85.19 | 0.63x |
| 2048 | 6144 | 4096 | 73.06 | 113.97 | 0.64x |
| 2048 | 7168 | 4096 | 83.50 | 131.70 | 0.63x |
| 2048 | 8192 | 4096 | 94.74 | 138.08 | 0.69x |
| 2048 | 12288 | 4096 | 133.14 | 196.18 | 0.68x |
| 2560 | 1280 | 4096 | 29.73 | 63.70 | 0.47x |
| 3072 | 7168 | 4096 | 121.12 | 174.32 | 0.69x |
| 4096 | 2560 | 4096 | 65.17 | 120.52 | 0.54x |
| 4096 | 4096 | 4096 | 98.39 | 133.41 | 0.74x |
| 4096 | 24576 | 4096 | 532.57 | 726.51 | 0.73x |
| 5120 | 34816 | 4096 | 1114.70 | 1299.17 | 0.86x |
| 6144 | 2048 | 4096 | 80.99 | 112.29 | 0.72x |
| 6144 | 4096 | 4096 | 142.46 | 182.01 | 0.78x |
| 7168 | 4096 | 4096 | 167.95 | 204.22 | 0.82x |
| 7168 | 6144 | 4096 | 236.32 | 286.04 | 0.83x |
| 8192 | 4096 | 4096 | 189.39 | 230.52 | 0.82x |
| 12288 | 4096 | 4096 | 272.72 | 333.30 | 0.82x |
| 17408 | 5120 | 4096 | 475.43 | 681.83 | 0.70x |

Secondary profiled device work in µs (sum of kernel durations; submitted outputs preallocated):

| K | N | M | Native vendor quant + matmul | MACaQ operator | Vendor / MACaQ |
|---:|---:|---:|---:|---:|---:|
| 512 | 2048 | 4096 | 13.13 | 34.73 | 0.38x |
| 768 | 2560 | 4096 | 18.82 | 44.47 | 0.42x |
| 1280 | 4096 | 4096 | 34.05 | 59.02 | 0.58x |
| 1536 | 2048 | 4096 | 24.75 | 46.52 | 0.53x |
| 2048 | 1024 | 4096 | 20.88 | 47.51 | 0.44x |
| 2048 | 3072 | 4096 | 38.88 | 72.99 | 0.53x |
| 2048 | 4096 | 4096 | 47.54 | 79.18 | 0.60x |
| 2048 | 6144 | 4096 | 66.26 | 104.09 | 0.64x |
| 2048 | 7168 | 4096 | 73.91 | 122.49 | 0.60x |
| 2048 | 8192 | 4096 | 83.37 | 129.36 | 0.64x |
| 2048 | 12288 | 4096 | 124.39 | 184.40 | 0.67x |
| 2560 | 1280 | 4096 | 25.74 | 57.61 | 0.45x |
| 3072 | 7168 | 4096 | 107.78 | 160.99 | 0.67x |
| 4096 | 2560 | 4096 | 60.02 | 112.75 | 0.53x |
| 4096 | 4096 | 4096 | 88.17 | 126.04 | 0.70x |
| 4096 | 24576 | 4096 | 457.59 | 590.83 | 0.77x |
| 5120 | 34816 | 4096 | 804.26 | 997.49 | 0.81x |
| 6144 | 2048 | 4096 | 71.23 | 104.53 | 0.68x |
| 6144 | 4096 | 4096 | 129.48 | 171.60 | 0.75x |
| 7168 | 4096 | 4096 | 155.36 | 195.72 | 0.79x |
| 7168 | 6144 | 4096 | 225.06 | 275.66 | 0.82x |
| 8192 | 4096 | 4096 | 180.35 | 220.13 | 0.82x |
| 12288 | 4096 | 4096 | 267.50 | 318.28 | 0.84x |
| 17408 | 5120 | 4096 | 443.56 | 641.60 | 0.69x |

### Grouped E=4 (M varies)

Repeated elapsed public-API time in µs/call (median of 15 trials of 20 calls; all outputs allocated inside call):

| K | N | M | Native vendor quant + matmul | MACaQ operator | Vendor / MACaQ |
|---:|---:|---:|---:|---:|---:|
| 512 | 2048 | 1536 | 36.40 | 62.45 | 0.58x |
| 768 | 2560 | 512 | 37.44 | 62.66 | 0.60x |
| 1280 | 4096 | 512 | 37.02 | 63.75 | 0.58x |
| 1536 | 2048 | 512 | 31.68 | 57.43 | 0.55x |
| 2048 | 1024 | 1536 | 31.57 | 55.77 | 0.57x |
| 2048 | 3072 | 1536 | 31.89 | 58.71 | 0.54x |
| 2048 | 4096 | 1536 | 32.45 | 58.44 | 0.56x |
| 2048 | 6144 | 1536 | 37.70 | 65.50 | 0.58x |
| 2048 | 7168 | 1536 | 39.54 | 74.46 | 0.53x |
| 2048 | 8192 | 1536 | 46.21 | 75.94 | 0.61x |
| 2048 | 12288 | 1536 | 60.63 | 102.66 | 0.59x |
| 2560 | 1280 | 512 | 31.25 | 59.88 | 0.52x |
| 3072 | 7168 | 512 | 37.87 | 65.86 | 0.58x |
| 4096 | 2560 | 1536 | 37.86 | 67.10 | 0.56x |
| 4096 | 4096 | 1536 | 47.99 | 80.19 | 0.60x |
| 4096 | 24576 | 1536 | 238.59 | 416.25 | 0.57x |
| 5120 | 34816 | 512 | 169.48 | 259.27 | 0.65x |
| 6144 | 2048 | 512 | 39.10 | 63.73 | 0.61x |
| 6144 | 4096 | 512 | 37.49 | 63.17 | 0.59x |
| 7168 | 4096 | 1536 | 72.55 | 116.25 | 0.62x |
| 7168 | 6144 | 1536 | 99.85 | 170.31 | 0.59x |
| 8192 | 4096 | 1536 | 84.44 | 129.03 | 0.65x |
| 12288 | 4096 | 512 | 56.06 | 85.78 | 0.65x |
| 17408 | 5120 | 512 | 95.20 | 149.03 | 0.64x |

Secondary profiled device work in µs (sum of kernel durations; submitted outputs preallocated):

| K | N | M | Native vendor quant + matmul | MACaQ operator | Vendor / MACaQ |
|---:|---:|---:|---:|---:|---:|
| 512 | 2048 | 1536 | 10.24 | 30.31 | 0.34x |
| 768 | 2560 | 512 | 10.08 | 26.82 | 0.38x |
| 1280 | 4096 | 512 | 12.36 | 28.15 | 0.44x |
| 1536 | 2048 | 512 | 10.58 | 26.88 | 0.39x |
| 2048 | 1024 | 1536 | 14.51 | 33.53 | 0.43x |
| 2048 | 3072 | 1536 | 22.41 | 46.64 | 0.48x |
| 2048 | 4096 | 1536 | 26.26 | 47.34 | 0.55x |
| 2048 | 6144 | 1536 | 32.19 | 61.89 | 0.52x |
| 2048 | 7168 | 1536 | 35.49 | 69.42 | 0.51x |
| 2048 | 8192 | 1536 | 38.94 | 71.40 | 0.55x |
| 2048 | 12288 | 1536 | 54.20 | 98.62 | 0.55x |
| 2560 | 1280 | 512 | 12.12 | 28.23 | 0.43x |
| 3072 | 7168 | 512 | 23.28 | 46.24 | 0.50x |
| 4096 | 2560 | 1536 | 30.07 | 59.88 | 0.50x |
| 4096 | 4096 | 1536 | 43.13 | 75.51 | 0.57x |
| 4096 | 24576 | 1536 | 192.85 | 317.08 | 0.61x |
| 5120 | 34816 | 512 | 149.79 | 209.08 | 0.72x |
| 6144 | 2048 | 512 | 18.52 | 37.64 | 0.49x |
| 6144 | 4096 | 512 | 28.34 | 49.53 | 0.57x |
| 7168 | 4096 | 1536 | 67.36 | 111.43 | 0.60x |
| 7168 | 6144 | 1536 | 91.76 | 162.98 | 0.56x |
| 8192 | 4096 | 1536 | 77.43 | 125.10 | 0.62x |
| 12288 | 4096 | 512 | 51.89 | 84.37 | 0.62x |
| 17408 | 5120 | 512 | 90.24 | 141.37 | 0.64x |
