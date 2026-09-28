# MX A8W4 baseline

**update v4：** [583例PR/DT复现说明](v4/README.md)、[950PR报告](v4/REPORT_950PR.md)、[全量结果](v4/results_950pr/comparison_final.csv)。

**950DT_9582实测：** [性能报告](v4/REPORT_950DT.md)、[逐例Excel](v4/results_950dt/mxa8w4_950DT_comparison.xlsx)、[583例CSV](v4/results_950dt/full/comparison.csv)。
576例平均耗时降低3.092%，最大回退3.954 µs；三个主网络均加速，另完成24例泛化及完整输出对照。

**新增2,400例950DT泛化：** [报告](v4/generalization_950dt/REPORT.md)、[逐例Excel](v4/generalization_950dt/results/analysis/mxa8w4_950DT_generalization_2400.xlsx)、[脚本与复现](v4/generalization_950dt/README.md)。
decode M=1～256、prefill M=256～1024；八组平均均加速，但 prefill NZ+bias 存在最大 +423.812 µs 回退，需继续调优。

Run `bench.py` in a fresh process with the selected custom package.
The suite contains the 3 main regression shapes and the 15 named reference
cases. Weight is NZ and transposed, A is FP8 E4M3FN, B is packed FP4 E2M1,
scales are E8M0, group size is 32, and bias is absent.
`--input-format nd` and `--bias` enable additional regression coverage.

```bash
source /usr/local/Ascend/cann/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=/absolute/path/to/packages/vendors/mxa8w4_nn
export LD_LIBRARY_PATH="$ASCEND_CUSTOM_OPP_PATH/op_api/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8

python3 bench.py --list-cases

python3 -u bench.py --cases all --check --profile \
  --label rollback --output results/rollback.json \
  --warmup 30 --iterations 60 --repeats 5 \
  --save-outputs results/rollback_outputs

# Switch the custom package in a fresh shell/process, then run:
python3 -u bench.py --cases all --check --profile \
  --label rewrite --output results/rewrite.json \
  --warmup 30 --iterations 60 --repeats 5 \
  --compare-outputs results/rollback_outputs
```

`--cases` accepts space- or comma-separated labels, `all`, `main`, `decode`
(M <= 64), or `prefill` (M >= 128). Main case aliases are `M1`, `M16`, `M64`.
Use different output filenames for independent runs: existing profiling
directories are rejected to prevent old traces contaminating new results.

Custom shapes can be repeated, optionally with explicit labels:

```bash
python3 bench.py --shape 1,1904,1816,fp16 --shape TAIL_N=16,7168,1032,bf16 \
  --check --profile --output results/custom.json
python3 bench.py --case-file cases.json --input-format nd --bias \
  --check --profile --output results/nd_bias.json
```

Without `--cases`, custom shape/file requests run only the supplied cases.
Adding `--cases main` also runs the three built-in main cases. With no case
selection options, the original 18 cases run. Automatically generated shape
labels contain M/K/N/dtype and are stable across input order. Existing labels
cannot be redefined to different shapes.

Case files accept JSON mappings such as
`{"G01": [1, 1904, 1816, "fp16"], "G02": [16, 7168, 1024, "bf16"]}`,
or JSON lists of objects with `tag`, `m`, `k`, `n`, `dtype` fields. A previous
benchmark JSON's `cases` array is also accepted. CSV uses the header
`tag,m,k,n,dtype`. Multiple `--case-file` options append more cases. MX A8W4
requires K aligned to 8; NZ weight also requires N aligned to 8. These are
checked before initializing the device.

`generalization_cases.json` contains 20 additional decode/prefill shapes,
including M and N tile boundaries and weights above L2 capacity.
`correctness_cases.json` contains 12 cases for exhaustive output checks:
eight small K/N tails and four M boundaries around the conversion-stage fence.
The latter use N=8192 to retain full M tiles on the 32-core test platform.
Run it with `--check --check-cols 0`, also with `--bias` and
`--input-format nd` to cover those paths.

`--profile` selects individual device Task durations from the profiler's
`kernel_details.csv`. The normalized `task_times.csv` preserves duration,
operator name/type, core type, block count, source CSV and repeat number.
The default captures all repeats in one profiler session and exports once
per case. Each group contains exactly `--iterations` operations and ends
with NPU synchronization. Tasks are ordered by their exact start timestamp
and assigned to groups; the exported count must equal repeats × iterations.
The original profiler CSVs retain all records. `--profile-export-per-repeat`
restores the older, slower separate-session/export method. The JSON records
`export_sessions` and the repeat definition so the measurement protocol is
visible when comparing results.
`timing.summary` contains individual-Task quantiles and sample statistics;
`timing.repeat_means_summary` also reports standard error across repeat means.
The default `--timing graph` instead captures `--iterations` operations into
one graph and times a single replay with NPU Events. Its statistics describe
batch means, including graph scheduling overhead. Neither method reports
Python-loop wall time as kernel time. Use the same timing method and repeat
configuration for both packages.

Every case performs a 16-column numerical smoke check before timing.
`--check` expands the check to 256 columns, including edges and distributed
positions; `--check-cols 0` checks the whole output. All M rows and all real K
elements participate. The reference decodes the exact quantized payload and
random 0.5/1/2 scales, accumulating in chunks to avoid expanding the complete
large FP4 weight. Bias, when enabled, is generated in the output dtype and
added before the final output cast. Enabling ND changes storage only; the
underlying values and default no-bias input fingerprints are unchanged.
Output comparison also requires identical input hashes.
Failure skips timing for that case and makes the process return a nonzero
status. A failed device call stops the run; the incremental JSON retains
completed cases and the traceback.

The NZ conversion intentionally specifies both types:

```python
torch_npu.npu_format_cast(
    packed_int8, 29,
    customize_dtype=torch.float8_e4m3fn,
    input_dtype=torch_npu.float4_e2m1fn_x2,
).t()
```

This selects logical K0=32, or 16 packed bytes, as required by the A8W4
prologue. A plain int8 format cast selects 32 packed bytes and is not a valid
input construction. Scale storage uses `(rows, ceil(K / 64), 2)`, including
K tails; the reference ignores padded scale groups beyond the real K.

JSON records command, seed, input hashes, toolkit version files, package
environment, device/software versions, source commit/dirty status, and the
actually loaded opapi/master libraries from `/proc/self/maps`, with file
hashes. Each result also records logical shapes, weight strides, NPU format,
storage size, accuracy, timing distribution and raw trace paths.

Repeated inputs measure warm-cache behavior. Compare runs with the device
otherwise idle. Recorded 950PR results are not extrapolated to 950DT: retain
the measured platform and separately assess HBM bandwidth and Cube/AIV
overlap for the target device.
