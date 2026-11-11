# Manual MatMulV3 comparison on 910B3

This folder contains the benchmark source, Python runner, parsers, and
FP32, BF16, and FP16 datasets. Build the harness against your installed
CANN SDK and use operator packages built from the two revisions you want
to compare.

## Build the two operator packages

Use separate checkouts of master and `codex/matmul-v3-mip-selector` on
`910`. Build the MatMulV3 custom OPP in each checkout with the same CANN
installation, architecture, and kernel build options. Use distinct vendor
names and separate install prefixes so each benchmark arm can load its
own package.

CANN's [custom operator build guide](https://gitcode.com/cann/ops-nn/blob/v8.5.0/docs/zh/develop/aicore_develop_guide.md)
documents the `--pkg`, `--soc`, `--ops`, and `--vendor_name` options.
For example, from the appropriate checkout:

```bash
cann=/home/xianfei/miniconda3/envs/triton-project/Ascend/cann-9.0.0
source "$cann/set_env.sh"
bash build.sh --pkg --soc=ascend910b --ops=mat_mul_v3,batch_mat_mul_v3 --vendor_name=bench_master
```

Use `bench_online` as the vendor name in the selector checkout. Confirm
the targets with that checkout's `build.sh --help`. Run each generated
installer with its custom install path option, for example
`bash /path/to/master-package.run --quiet --install-path=/path/to/master/install`.
Use a separate prefix for online. Pass the resulting **vendor directory**
to the comparison.
It must contain `op_api/lib` and
`op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so`.

If the direct BF16 path needs the benchmark dtype registration, apply
[the registration patch](benchmark_infer_dtype.patch) to both benchmark
build checkouts before building their packages. This was required by
the direct BF16 path in the original CANN 9.0.0 experiment.
Use `git apply --check /absolute/path/to/benchmark_infer_dtype.patch`
in each build checkout to check applicability before applying it.

## Build and run the benchmark

From this folder in the selector checkout on `910`:

```bash
cann=/home/xianfei/miniconda3/envs/triton-project/Ascend/cann-9.0.0
bash build.sh "$cann"

# Set these to your actual installed vendor directories.
master=/path/to/master/install/vendors/bench_master_nn
online=/path/to/online/install/vendors/bench_online_nn
results="$PWD/build/results_$(date +%Y%m%d_%H%M%S)"
device=5  # Pick an idle device.

compare() {
    local dtype="$1"
    shift
    python3 compare.py --dtype "$dtype" --device "$device" \
        --cann-root "$cann" --master-package "$master" --online-package "$online" \
        --out "$results/$dtype" --check-control "$@"
}

compare fp32 --shape 8192 4096 32768
compare bf16 --shape 49152 384 1536
compare fp16 --shape 16 16 102400
```

The runner loads the CANN environment and calls `msprof` and `npu-smi`.
The harness runs direct cached MatMulV3 with same-type, ND,
non-transposed operands and no bias. The online arm enables
`MMV3_ONLINE_SELECTOR=1` plus `MMV3_ONLINE_BF16_EXPERIMENT=1` for BF16
or `MMV3_ONLINE_ROW_READ_PROFILE=1` for FP16. With `--check-control`,
the online package with its selector disabled must emit master's tile.
Optional `--master-source` and `--online-source` flags check source
path prefixes in the CANN tiling log.

## Run a dataset or a subset

Each dtype has a bundled 100-shape dataset. Omit `--shape` to use the
whole dataset, or use `--indices 0,14,61` to select cases by zero-based
index. Supply `--dataset /path/to/shapes.json` for a custom JSON array
of `[M,N,K]` triples. Use a fresh output directory for each run. For
parallel runs, assign one process per idle device and a separate
`--out` directory to each process.

The default is two timing rounds, with arm order reversed in the
second round. Each round has five warmups and five profiled kernel
tasks. `--rounds 1` runs a quick smoke check. Per-shape folders contain
the correctness audit, emitted tiles, timing logs, and profiler output.
`comparison.csv` reports median kernel times in microseconds.
`master_over_online` above 1 favors online. `config.json` records the
parameters and both host library hashes.
