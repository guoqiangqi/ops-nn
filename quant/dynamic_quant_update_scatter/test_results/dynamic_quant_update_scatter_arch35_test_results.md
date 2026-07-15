# DynamicQuantUpdateScatter Ascend 950 Test Results

Date: 2026-07-13

| Validation | Status | Evidence |
|---|---|---|
| Golden benchmark self-test | PENDING | Run `python3 tests/benchmark/dynamic_quant_update_scatter_benchmark.py --self-test` |
| Python syntax | PENDING | Benchmark and TTK plugin |
| YAML and binary JSON parse | PENDING | `spec.yaml` and Ascend 950 binary JSON |
| Arch35 host UT | PENDING | Must compile and execute the arch35 `test_*_tiling.cpp` source |
| Ascend 950 opkernel build | PENDING | Four FP16/BF16 and INT32/INT64 objects |
| Clean package build and installation | PENDING | Complete `.run`, not an object-only deployment |
| Source and binary freshness | PENDING | Timestamp, source diff, and object MD5 checks |
| TTK CSV validation | PENDING | Standard arch35 ST CSV |
| TTK release-binary functional test | PENDING | Critical and low cases with seed 42 and process count 1 |
| Functional XLSX | PENDING | Generated from the archived raw TTK CSV |
| Full generalization | NOT_RUN | No full campaign is claimed until it is run |
| Dedicated performance study | NOT_RUN | NumPy timing is not an NPU performance conclusion |
| Dedicated precision campaign | NOT_RUN | Functional golden comparison is separate from a precision campaign |

This file is updated only with evidence produced from the current repository source and a freshness-verified deployed
package.
