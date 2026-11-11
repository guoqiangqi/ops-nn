# Manual MatMulV3 comparison on 910C

This is the 910B3 harness adapted for this machine: eight Ascend910_9372
boards, two chips each, CANN 9.0.0 under the `triton-project` conda env.
The benchmark source, parsers, dtype datasets, and BF16 registration patch
are the same. Two things change.

Build operator packages with `--soc=ascend910_93`. A package built for
`ascend910b` does not contain the 910C kernels. `--device` is the chip
logic id from `npu-smi info -m` (0–15). The runner maps that id to the
board and chip before the idle check, because the process table is keyed
by NPU id and chip id, not by logic id.

Ascend910_9372 reports 20 cube cores, the same L1/L0/L2 sizes as 910B3,
and no `bf16` L1-to-BT dtype. The host selector gate
(`aicNum == 20`, L0C-to-out, and `supportL12BtBf16 == false`) therefore
still opens for the same ND, non-transposed, no-bias, same-type shapes.
The online environment switches stay the same.

## One package, two arms

Build this selector checkout once and pass that vendor directory as both
packages. The master arm leaves `MMV3_ONLINE_SELECTOR` unset. The online
arm is the same library with the selector enabled. This compares the
selector switch inside one binary. It does not compare this branch with a
clean master binary. Omit `--check-control`: with one package, the
selector-disabled launch is the master arm.

`compare.py` loads CANN itself. It drops any inherited `PYTHONPATH` before
sourcing `set_env.sh`, then puts `triton-project/bin` first on `PATH`, so
TBE uses that env's Python 3.10 and its own `numpy`. A leftover
`PYTHONPATH` from another interpreter (for example the base 3.14 env)
otherwise shadows that `numpy` and the compile fails while importing it.

If the shell has `set -u`, run `set +u` before sourcing `set_env.sh`.
The script reads `PYTHONPATH`, `LD_LIBRARY_PATH`, and `CMAKE_PREFIX_PATH`.

```bash
source /home/xianfei/miniconda3/etc/profile.d/conda.sh
conda activate triton-project
set +u
cann=/home/xianfei/miniconda3/envs/triton-project/Ascend/cann
source "$cann/set_env.sh"
cd /home/xianfei/dev/ops-nn-sribd
bash build.sh --pkg --soc=ascend910_93 \
  --ops=mat_mul_v3,batch_mat_mul_v3 --vendor_name=bench_online
bash build_out/cann-ops-nn-bench_online-linux.aarch64.run \
  --quiet --install-path=$HOME/mmv3_pkg/online

cd experimental/mip_selector/manual_compare_910c
bash build.sh "$cann"
pkg=$HOME/mmv3_pkg/online/vendors/bench_online_nn

# Logic ids are the third column of `npu-smi info -m`. Skip MCU rows.
# NPU 2 chip 1 is logic id 5. The output directory must not already exist.
npu-smi info -m
python3 compare.py --dtype fp16 --device 5 \
  --cann-root "$cann" --master-package "$pkg" --online-package "$pkg" \
  --out build/fp16_100_same_package
```

That command runs the bundled 100-shape FP16 dataset. Add
`--shape 8192 4096 32768` and `--rounds 1` for a one-shape smoke check.
The vendor directory must contain `op_api/lib` and
`op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so`.

## Two operator packages

To compare a clean master binary with this selector branch, build both
checkouts with this CANN and distinct vendor names (`bench_master` and
`bench_online`). Install each `.run` into its own prefix and pass the two
vendor directories. Distinct paths that contain the same host-library
SHA-256 are rejected. `--check-control` then launches the online package
with the selector disabled and requires that tile to match the master arm.

If the direct BF16 path needs the benchmark dtype registration, apply
[the registration patch](benchmark_infer_dtype.patch) to both build
checkouts before building their packages. Use
`git apply --check /absolute/path/to/benchmark_infer_dtype.patch` in each
checkout to check applicability before applying it.

## What each launch does

The harness runs direct `aclop` MatMulV3 with same-type, ND,
non-transposed operands and no bias. Both arms set
`MMV3_SKIP_LEGACY_OP_CACHE=1` and `IGNORE_INFER_ERROR=1`. The cache
variable skips the optional legacy tiling-result hook, which this
standalone package does not provide. It does not skip device-binary
compilation. The online arm also sets `MMV3_ONLINE_SELECTOR=1`, plus
`MMV3_ONLINE_BF16_EXPERIMENT=1` for BF16 or
`MMV3_ONLINE_ROW_READ_PROFILE=1` for FP16.

The package build produces the host tiling library and the kernel
template. It does not produce one device binary for every shape.
MatMulV3 specializes the Ascend C template when the shape is known, and
bisheng compiles that specialization on the first launch. The binary hash
includes the shape's tiling data, so a new shape is a new compile even
when the tiling key is unchanged. Later repetitions of the same launch
reuse the binary, and the two arms share it when they emit the same tile.
A 100-shape run spends most of its time in that first-launch compile.
Kernel-compile progress is printed as dots on stdout and can share the
line with the harness JSON; the runner reads the JSON from that line.

On CANN 9.0.0 the profiled task is named
`te_matmulv3_<hash>_<tiling_key>`. `parse_profile.py` matches `matmulv3`
without regard to case. A plain base tile is `KERNEL_AICORE`. Split-core
and nd2nz tiles are `MIX_AIC`.

Optional `--master-source` and `--online-source` flags check source
path prefixes in the CANN tiling log.

## Run a dataset or a subset

Each dtype has a bundled 100-shape dataset. Omit `--shape` to use the
whole dataset, or use `--indices 0,14,61` to select cases by zero-based
index. Supply `--dataset /path/to/shapes.json` for a custom JSON array
of `[M,N,K]` triples. Use a fresh output directory for each run. For
parallel runs, assign one process per idle logic id and a separate
`--out` directory to each process. Two chips on the same board are
different logic ids; keep each one to a single process.

The default is two timing rounds, with arm order reversed in the
second round. Each round has five warmups and five profiled kernel
tasks. `--rounds 1` runs a quick smoke check. Per-shape folders contain
the correctness audit, emitted tiles, timing logs, and profiler output.
`comparison.csv` reports median kernel times in microseconds. Its mode
columns are `tilingEnableSplitCore` for the master arm and then the
online arm, which is also the `modes=` pair printed as each shape
finishes. `master_over_online` above 1 favors online. `tile_changed` is
true when any recorded tile field differs, not only the mode.
`config.json` records the parameters, whether both arms used one
package, and both host library hashes.
