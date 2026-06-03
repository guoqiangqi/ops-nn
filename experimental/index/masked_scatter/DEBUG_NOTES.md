# MaskedScatter same-name debug notes

## Goal

Run `experimental/index/masked_scatter` as `MaskedScatter` without the `CustomMaskedScatter` prefix and pass at least one correctness case from `/mnt/workspace/case_acl`.

## Environment

- Repo: `/mnt/workspace/ops-nn_6454`
- Branch: `masked_scatter_9.0.0-beta.1`
- CANN runtime used locally: `/home/developer/Ascend/cann-8.5.2`
- Case used for iteration:

```bash
source /home/developer/Ascend/cann-8.5.2/bin/setenv.bash
export OPS_BUILD=/mnt/workspace/ops-nn_6454/build
export OPS_PKG=/mnt/workspace/ops-nn_6454/build_out/_CPack_Packages/Linux/External/cann-ops-nn-custom-linux.aarch64.run/packages/vendors/custom_nn
export LD_LIBRARY_PATH="$OPS_BUILD:$OPS_PKG/op_api/lib:/home/developer/Ascend/cann-8.5.2/lib64:$LD_LIBRARY_PATH"
export ASCEND_CUSTOM_OPP_PATH="$OPS_PKG"
export ASCEND_OPP_PATH=/home/developer/Ascend/cann-8.5.2/opp
cd /mnt/workspace/case_acl/aclnn_masked_scatter_correctness_9
./build/execute_masked_scatter_op --case_name Test_001 --timestamp 20260602153214
```

## Observed failure

The same-name build fails in `GetWorkspaceSize`.

Latest reproduced plog:

```text
[masked_scatter_tiling.cpp:58][OP_PROTO][Tiling4MaskedScatter] OpName:[MaskedScatter] "compile_info is nullptr!"
[indv_executor.cpp:713][NNOP][NnopbaseExecutorDoTiling] OpName:[MaskedScatter_0] MaskedScatter do tiling failed
```

That log message does not come from the experimental tiling implementation in this repo. It matches the built-in CANN `MaskedScatter` tiling path, so runtime tiling is still being intercepted by the built-in operator.

## Attempts and findings

1. The previous `CustomMaskedScatter` commit works, which suggests kernel and tiling logic are basically usable when the op type does not collide.
2. `libcust_opapi.so` exports `aclnnMaskedScatter` and `aclnnMaskedScatterGetWorkspaceSize`; the case binary needs `LD_LIBRARY_PATH` to find it.
3. The CANN runtime contains built-in `MaskedScatter` resources under `/home/developer/Ascend/cann-8.5.2/opp/built-in/op_impl/ai_core/tbe/...`, and `libopapi.so` contains related masked scatter symbols.
4. A same-name build using manual `op_api/aclnn_masked_scatter.cpp` and `ACLNNTYPE aclnn_exclude` failed with the built-in tiling log above.
5. Preloading custom `libcust_opmaster_rt2.0.so` and `libcust_opsproto_rt2.0.so` did not change the failure; the built-in tiling was still selected.
6. Calling `gert::OppPackageUtils::LoadAllOppPackage()` in opapi was also tried in `/mnt/workspace/ops-nn_6454_same_name_test`; it still failed with the same built-in tiling log.
7. Changing `op_host/CMakeLists.txt` to match `gather_elements_v3`:

```cmake
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE masked_scatter ACLNNTYPE aclnn)
```

successfully makes opbuild generate `build/autogen/aclnn_masked_scatter.cpp` and compile `opbuild_gen_aclnn_all`. The package builds, but the single correctness case still fails with the built-in tiling log.

## Passing verification

The same package passes `Test_001` when installed into an OPP root that has vendor priority config.

Temporary OPP root used for verification:

```bash
rm -rf /mnt/workspace/tmp_masked_opp
mkdir -p /mnt/workspace/tmp_masked_opp
ln -s /home/developer/Ascend/cann-8.5.2/opp/built-in /mnt/workspace/tmp_masked_opp/built-in
for f in scene.info version.info ascend_install.info; do
  [ -e /home/developer/Ascend/cann-8.5.2/opp/$f ] && \
    ln -s /home/developer/Ascend/cann-8.5.2/opp/$f /mnt/workspace/tmp_masked_opp/$f
done

cd /mnt/workspace/ops-nn_6454/build_out/_CPack_Packages/Linux/External/cann-ops-nn-custom-linux.aarch64.run
source /home/developer/Ascend/cann-8.5.2/bin/setenv.bash
export ASCEND_OPP_PATH=/mnt/workspace/tmp_masked_opp
bash install.sh --quiet
cat /mnt/workspace/tmp_masked_opp/vendors/config.ini
# load_priority=custom_nn
```

Passing run:

```bash
source /home/developer/Ascend/cann-8.5.2/bin/setenv.bash
export ASCEND_OPP_PATH=/mnt/workspace/tmp_masked_opp
export ASCEND_CUSTOM_OPP_PATH=/mnt/workspace/tmp_masked_opp/vendors/custom_nn
export LD_LIBRARY_PATH=/mnt/workspace/tmp_masked_opp/vendors/custom_nn/op_api/lib:/home/developer/Ascend/cann-8.5.2/lib64:$LD_LIBRARY_PATH
cd /mnt/workspace/case_acl/aclnn_masked_scatter_correctness_9
./build/execute_masked_scatter_op --case_name Test_001 --timestamp 20260602153214
```

Observed output:

```text
[INFO]  Successfully generated output for 'Test_001' !
```

The generated output also matches the existing golden file exactly:

```bash
cmp -s \
  /mnt/workspace/case_acl/op_test_acl/op_test/maskedscatter_test_001_20260602153214/output/x.bin \
  /mnt/workspace/case_acl/op_test_acl/op_test/maskedscatter_test_001_20260602153214/output/golden_x.bin
# exit code 0
```

Python `float16` compare result:

```text
shape (5525,) (5525,)
equal True
max_abs 0.0
diff_count 0
```

Full `ascendoptest` run also passes one correctness case. Important detail: run it from
`/mnt/workspace/case_acl` and pass `-a aclnn_masked_scatter_correctness_9` as a relative path.
Passing an absolute aclnn dir makes this version of `run_test.py` build an invalid executable path
like `.//mnt/workspace/...`.

```bash
source /home/developer/Ascend/cann-8.5.2/bin/setenv.bash
export ASCEND_OPP_PATH=/mnt/workspace/tmp_masked_opp
export ASCEND_CUSTOM_OPP_PATH=/mnt/workspace/tmp_masked_opp/vendors/custom_nn
export LD_LIBRARY_PATH=/mnt/workspace/tmp_masked_opp/vendors/custom_nn/op_api/lib:/home/developer/Ascend/cann-8.5.2/lib64:$LD_LIBRARY_PATH
cd /mnt/workspace/case_acl
python -B /mnt/workspace/ascendoptest/run_test.py \
  -i /mnt/workspace/case_acl/op.json \
  -c /mnt/workspace/case_acl/case_9_correctness.json \
  -a aclnn_masked_scatter_correctness_9 \
  -n Test_001 \
  -r /mnt/workspace/case_acl/result_masked_scatter_same_name_ascendoptest.csv
```

Observed output:

```text
case_name: Test_001, output_name: x  compare passed
```

Result CSV:

```text
Test_001, x, op_test_acl/op_test/maskedscatter_test_001_20260603130056/output/x.bin, op_test_acl/op_test/maskedscatter_test_001_20260603130056/output/golden_x.bin,pass
```

The output and golden generated by `ascendoptest` are also binary-identical:

```bash
cmp -s \
  /mnt/workspace/case_acl/op_test_acl/op_test/maskedscatter_test_001_20260603130056/output/x.bin \
  /mnt/workspace/case_acl/op_test_acl/op_test/maskedscatter_test_001_20260603130056/output/golden_x.bin
# exit code 0
```

## Current interpretation

The build path issue is real: `masked_scatter` was the only experimental op using `DIR <op root>` plus `ACLNNTYPE aclnn_exclude`, while `gather_elements_v3` uses generated aclnn from `op_host`. However, the remaining failure is runtime collision resolution. In a non-static custom package, generated opapi is compiled without `ACLNN_WITH_BINARY`, so `NnopbaseAddOpTypeId` is not called. `NnopbaseGetExecutor(..., "MaskedScatter", ...)` then resolves by global op type and picks the built-in `MaskedScatter` tiling first.

For same-name custom override, setting `ASCEND_CUSTOM_OPP_PATH` directly to the extracted package is not enough in this environment. Installing the package under an OPP root so that `${ASCEND_OPP_PATH}/vendors/config.ini` contains `load_priority=custom_nn` makes `gert::OppPackageUtils::LoadAllOppPackage()`/nnopbase load custom resources before the built-in package, and the case passes.

Next things to verify:

- Whether a static/binary-resource opapi can carry custom host resources and call `NnopbaseAddOpTypeId` for `MaskedScatter`.
- Whether this should be documented as the required deployment mode for same-name custom operators, or automated in the test wrapper.
