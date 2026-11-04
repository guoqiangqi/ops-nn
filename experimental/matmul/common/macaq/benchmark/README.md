# ops-nn MACAQ: performance against native CANN

**Accuracy at competitive small-batch latency:** the separate Qwen3-0.6B CPU-reference pilot reduces perplexity from 33.4286 (ordinary W4A4) to 25.4962 (MACAQ), a 23.7% reduction. Actual NPU projection NMSE improves against both native scaling presets on all nine fixed projections. [Accuracy tables, plots and evaluation limits](accuracy.md). The model accuracy and kernel latency studies are separate; large-case latency losses remain below.

These results measure the modified working tree whose source hashes are recorded in the metadata. The base-source study remains available in [the earlier report](submitted-source-before-optimization.md). Kernel execution remains fully fused in one mixed Vector/Cube launch.

The ops-nn API accepts raw D; normalization and repetition now execute in UB within the fused kernel.

Raw D normalization and its UB layout are part of the one fused kernel; no separate diagonal preparation launch remains.

Independent baseline: native `npu_dynamic_mx_quant` followed by `npu_quant_matmul`, or `npu_grouped_matmul` for grouped workloads. The activation quantizer uses block32 E2M1, round-to-even and `scale_alg=0`. The baseline omits the MACAQ diagonal and Hadamard transform. MACAQ is our contribution and its split implementations are ablations. Each algorithm is checked against its own CPU reference.

The source commits in metadata identify base commits; file hashes pin the modified working tree used in this experiment. File hashes identify the measured MACAQ sources included in this PR.

Ascend 950, CANN 9.3 weekly, torch 2.9.0 / torch_npu 2.9.0.post2, TileLang 0.1.15. Each case uses 20 warmups and 15 rotated trials of 20 eager calls, synchronized around each trial bracket. Two distinct activation buffers with identical deterministic values alternate between calls. All arms allocate outputs inside every timed call; intermediate allocations count. Static packed weights/layout views are prepared outside calls. ops-nn accepts raw D and normalizes it inside the fused kernel; TileLang accepts its documented prepared D and scale pairs. Compilation and calibration are excluded. No explicit cache flush is used. This measures repeated public-API execution, not single-request latency, graph replay or model throughput. The MACAQ and vendor arms for each case use the same NPU under the same scheduler lock.

The complete raw records, including all per-trial samples, are in [ops_nn_extension-elapsed.json](ops_nn_extension-elapsed.json). This standard JSON array preserves the original 96 JSON Lines records.

All 384 full-output checks passed at BF16 rtol=atol=1/128. The 96 cases cover all 24 supported (K,N) pairs at dense M=16,128,4096 and four-expert grouped workloads. Grouped rows use one ops-nn alignment unit per expert; alignment padding is included identically in both arms. Win counts compare sample medians and do not establish statistical significance.

![All elapsed ratios](ops_nn_extension-elapsed.png)

| Workload | Vendor / MACAQ geomean | Wins | Ratio range |
|---|---:|---:|---:|
| Dense M=16 | 1.507x | 24/24 | 1.226–1.680x |
| Dense M=128 | 1.412x | 21/24 | 0.884–1.690x |
| Dense M=4096 | 0.831x | 1/24 | 0.627–1.580x |
| Grouped E=4 | 1.001x | 11/24 | 0.657–1.738x |

Overall: **57/96 median wins; 1.154x geometric mean vendor/MACAQ**. The paired-trial within-run bootstrap 95% interval is 1.146–1.157x; it does not include across-run or systematic uncertainty. An equal-call mixture (one call per configuration) has total vendor/MACAQ time ratio 0.930x. This weights time spent on larger cases more heavily than the equal-case geometric mean of ratios. Ratios below one are losses and remain in the table and plot. Aggregate parity does not mean that every shape matches the vendor. No claim of an all-shape speedup is made. Accuracy is measured in a separate [held-out study](accuracy.md); these kernel timings are not model-level speed-and-accuracy results.

## Complete table

| Case | Workload | M | K | N | MACAQ µs | Vendor µs | Vendor / MACAQ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | dense | 16 | 512 | 2048 | 21.238 | 32.450 | 1.528x |
| 1 | dense | 128 | 512 | 2048 | 21.134 | 34.214 | 1.619x |
| 2 | dense | 4096 | 512 | 2048 | 21.622 | 34.151 | 1.580x |
| 3 | grouped | 1536 | 512 | 2048 | 20.997 | 36.221 | 1.725x |
| 4 | dense | 16 | 768 | 2560 | 19.840 | 32.680 | 1.647x |
| 5 | dense | 128 | 768 | 2560 | 21.034 | 32.574 | 1.549x |
| 6 | dense | 4096 | 768 | 2560 | 34.975 | 32.754 | 0.936x |
| 7 | grouped | 512 | 768 | 2560 | 20.884 | 35.527 | 1.701x |
| 8 | dense | 16 | 1280 | 4096 | 20.438 | 33.087 | 1.619x |
| 9 | dense | 128 | 1280 | 4096 | 19.851 | 33.551 | 1.690x |
| 10 | dense | 4096 | 1280 | 4096 | 50.638 | 36.707 | 0.725x |
| 11 | grouped | 512 | 1280 | 4096 | 20.481 | 35.188 | 1.718x |
| 12 | dense | 16 | 1536 | 2048 | 20.072 | 32.910 | 1.640x |
| 13 | dense | 128 | 1536 | 2048 | 20.248 | 32.787 | 1.619x |
| 14 | dense | 4096 | 1536 | 2048 | 34.499 | 33.372 | 0.967x |
| 15 | grouped | 512 | 1536 | 2048 | 20.428 | 35.498 | 1.738x |
| 16 | dense | 16 | 2048 | 1024 | 20.497 | 33.111 | 1.615x |
| 17 | dense | 128 | 2048 | 1024 | 20.498 | 32.328 | 1.577x |
| 18 | dense | 4096 | 2048 | 1024 | 35.309 | 33.063 | 0.936x |
| 19 | grouped | 1536 | 2048 | 1024 | 21.515 | 36.279 | 1.686x |
| 20 | dense | 16 | 2048 | 3072 | 20.446 | 32.381 | 1.584x |
| 21 | dense | 128 | 2048 | 3072 | 20.544 | 32.806 | 1.597x |
| 22 | dense | 4096 | 2048 | 3072 | 62.057 | 43.993 | 0.709x |
| 23 | grouped | 1536 | 2048 | 3072 | 31.073 | 36.133 | 1.163x |
| 24 | dense | 16 | 2048 | 4096 | 20.166 | 32.810 | 1.627x |
| 25 | dense | 128 | 2048 | 4096 | 20.400 | 33.129 | 1.624x |
| 26 | dense | 4096 | 2048 | 4096 | 71.091 | 52.688 | 0.741x |
| 27 | grouped | 1536 | 2048 | 4096 | 33.467 | 35.654 | 1.065x |
| 28 | dense | 16 | 2048 | 6144 | 21.359 | 32.740 | 1.533x |
| 29 | dense | 128 | 2048 | 6144 | 20.684 | 32.787 | 1.585x |
| 30 | dense | 4096 | 2048 | 6144 | 97.638 | 73.718 | 0.755x |
| 31 | grouped | 1536 | 2048 | 6144 | 47.342 | 34.858 | 0.736x |
| 32 | dense | 16 | 2048 | 7168 | 19.471 | 28.090 | 1.443x |
| 33 | dense | 128 | 2048 | 7168 | 20.348 | 28.029 | 1.377x |
| 34 | dense | 4096 | 2048 | 7168 | 118.090 | 80.153 | 0.679x |
| 35 | grouped | 1536 | 2048 | 7168 | 55.975 | 40.963 | 0.732x |
| 36 | dense | 16 | 2048 | 8192 | 19.857 | 28.133 | 1.417x |
| 37 | dense | 128 | 2048 | 8192 | 18.953 | 27.983 | 1.476x |
| 38 | dense | 4096 | 2048 | 8192 | 120.115 | 92.623 | 0.771x |
| 39 | grouped | 1536 | 2048 | 8192 | 58.231 | 42.085 | 0.723x |
| 40 | dense | 16 | 2048 | 12288 | 20.047 | 28.436 | 1.418x |
| 41 | dense | 128 | 2048 | 12288 | 20.221 | 28.482 | 1.409x |
| 42 | dense | 4096 | 2048 | 12288 | 175.489 | 132.120 | 0.753x |
| 43 | grouped | 1536 | 2048 | 12288 | 85.874 | 60.559 | 0.705x |
| 44 | dense | 16 | 2560 | 1280 | 19.230 | 27.890 | 1.450x |
| 45 | dense | 128 | 2560 | 1280 | 19.941 | 27.780 | 1.393x |
| 46 | dense | 4096 | 2560 | 1280 | 45.481 | 28.652 | 0.630x |
| 47 | grouped | 512 | 2560 | 1280 | 20.830 | 30.377 | 1.458x |
| 48 | dense | 16 | 3072 | 7168 | 20.334 | 28.483 | 1.401x |
| 49 | dense | 128 | 3072 | 7168 | 20.011 | 28.047 | 1.402x |
| 50 | dense | 4096 | 3072 | 7168 | 155.966 | 117.966 | 0.756x |
| 51 | grouped | 512 | 3072 | 7168 | 31.626 | 32.235 | 1.019x |
| 52 | dense | 16 | 4096 | 2560 | 19.303 | 28.227 | 1.462x |
| 53 | dense | 128 | 4096 | 2560 | 20.587 | 27.848 | 1.353x |
| 54 | dense | 4096 | 4096 | 2560 | 102.514 | 64.301 | 0.627x |
| 55 | grouped | 1536 | 4096 | 2560 | 42.885 | 32.343 | 0.754x |
| 56 | dense | 16 | 4096 | 4096 | 19.611 | 28.162 | 1.436x |
| 57 | dense | 128 | 4096 | 4096 | 19.994 | 27.711 | 1.386x |
| 58 | dense | 4096 | 4096 | 4096 | 117.152 | 96.327 | 0.822x |
| 59 | grouped | 1536 | 4096 | 4096 | 57.708 | 45.975 | 0.797x |
| 60 | dense | 16 | 4096 | 24576 | 21.728 | 29.819 | 1.372x |
| 61 | dense | 128 | 4096 | 24576 | 33.846 | 30.046 | 0.888x |
| 62 | dense | 4096 | 4096 | 24576 | 670.467 | 633.301 | 0.945x |
| 63 | grouped | 1536 | 4096 | 24576 | 311.702 | 209.262 | 0.671x |
| 64 | dense | 16 | 5120 | 34816 | 37.550 | 46.312 | 1.233x |
| 65 | dense | 128 | 5120 | 34816 | 54.111 | 50.562 | 0.934x |
| 66 | dense | 4096 | 5120 | 34816 | 1290.524 | 1129.110 | 0.875x |
| 67 | grouped | 512 | 5120 | 34816 | 199.158 | 158.745 | 0.797x |
| 68 | dense | 16 | 6144 | 2048 | 20.635 | 33.866 | 1.641x |
| 69 | dense | 128 | 6144 | 2048 | 20.860 | 32.855 | 1.575x |
| 70 | dense | 4096 | 6144 | 2048 | 95.068 | 78.469 | 0.825x |
| 71 | grouped | 512 | 6144 | 2048 | 21.376 | 35.725 | 1.671x |
| 72 | dense | 16 | 6144 | 4096 | 20.636 | 32.903 | 1.594x |
| 73 | dense | 128 | 6144 | 4096 | 21.090 | 33.255 | 1.577x |
| 74 | dense | 4096 | 6144 | 4096 | 162.253 | 143.892 | 0.887x |
| 75 | grouped | 512 | 6144 | 4096 | 32.003 | 36.479 | 1.140x |
| 76 | dense | 16 | 7168 | 4096 | 20.069 | 33.709 | 1.680x |
| 77 | dense | 128 | 7168 | 4096 | 20.890 | 33.156 | 1.587x |
| 78 | dense | 4096 | 7168 | 4096 | 184.197 | 165.123 | 0.896x |
| 79 | grouped | 1536 | 7168 | 4096 | 94.007 | 71.674 | 0.762x |
| 80 | dense | 16 | 7168 | 6144 | 21.261 | 32.988 | 1.552x |
| 81 | dense | 128 | 7168 | 6144 | 21.479 | 34.146 | 1.590x |
| 82 | dense | 4096 | 7168 | 6144 | 266.188 | 233.132 | 0.876x |
| 83 | grouped | 1536 | 7168 | 6144 | 147.930 | 97.194 | 0.657x |
| 84 | dense | 16 | 8192 | 4096 | 20.218 | 33.449 | 1.654x |
| 85 | dense | 128 | 8192 | 4096 | 21.538 | 33.948 | 1.576x |
| 86 | dense | 4096 | 8192 | 4096 | 209.250 | 187.151 | 0.894x |
| 87 | grouped | 1536 | 8192 | 4096 | 108.657 | 81.258 | 0.748x |
| 88 | dense | 16 | 12288 | 4096 | 21.380 | 32.710 | 1.530x |
| 89 | dense | 128 | 12288 | 4096 | 28.234 | 33.062 | 1.171x |
| 90 | dense | 4096 | 12288 | 4096 | 307.382 | 274.643 | 0.893x |
| 91 | grouped | 512 | 12288 | 4096 | 64.468 | 54.763 | 0.849x |
| 92 | dense | 16 | 17408 | 5120 | 27.870 | 34.181 | 1.226x |
| 93 | dense | 128 | 17408 | 5120 | 38.337 | 33.879 | 0.884x |
| 94 | dense | 4096 | 17408 | 5120 | 676.690 | 566.474 | 0.837x |
| 95 | grouped | 512 | 17408 | 5120 | 127.581 | 89.300 | 0.700x |
