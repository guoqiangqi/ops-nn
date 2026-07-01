# MaxPool3d Ascend C Operator Project

This directory packages the V14-1 MaxPool3D implementation as an independent
ops-nn operator project for Ascend 910B3.

The operator identity is deliberately consistent:

| Layer | Name |
|---|---|
| Directory and build key | `max_pool3d` |
| Framework type | `MaxPool3d` |
| Kernel symbol | `max_pool3d` |
| Generated aclnn API | `aclnnMaxPool3d` |

The existing repository operator `MaxPool3D` maps to `max_pool3_d`; it is a
different project and must not be used to verify this implementation.

## Layout

```text
max_pool3d/
|-- CMakeLists.txt
|-- examples/
|   |-- test_aclnn_max_pool3d.cpp
|   `-- test_geir_max_pool3d.cpp
|-- op_graph/
|   |-- CMakeLists.txt
|   |-- max_pool3d_proto.h
|   `-- max_pool3d_graph_infer.cpp
|-- op_host/
|   |-- CMakeLists.txt
|   |-- max_pool3d_def.cpp
|   |-- max_pool3d_infershape.cpp
|   `-- max_pool3d_tiling.cpp
|-- op_kernel/
|   |-- max_pool3d.cpp
|   |-- max_pool3d_common.h
|   |-- max_pool3d_tiling_data.h
|   `-- max_pool3d_tiling_key.h
`-- tests/
```

The root CMake file only discovers component directories. The operator is
registered with the parent build system from `op_host/CMakeLists.txt`:

```cmake
add_modules_sources(OPTYPE max_pool3d ACLNNTYPE aclnn)
```

This is what creates `OP_NAME;max_pool3d` in
`build/tmp/ops_config.txt`. Without that entry, `build.sh --ops=max_pool3d`
fails in `dependency_parser.py` before compiling any MaxPool3d source.

## Tiling And Kernel ABI

Host and AI Core share `MaxPool3dTilingData` from
`op_kernel/max_pool3d_tiling_data.h`. Dtype specialization uses an Ascend C
template tiling key:

| Template mode | dtype |
|---|---|
| `0` | float32 |
| `1` | float16 |
| `2` | bfloat16 |

The framework kernel argument order is:

```cpp
max_pool3d(x, y, workspace, tiling)
```

## Generic Tile Pipeline

The V14 generic performance framework is selected by Host tiling for aligned
FP32/FP16 inputs whose complete W input span fits in a 16 KiB UB slot.

The framework provides:

- output-W tiling instead of one-output-at-a-time execution;
- one input-span copy per KD/KH plane, reused by all overlapping KW windows;
- two input queue slots for next-span prefetch during current-span reduction;
- incremental W/H/D/N (and C for NCDHW) coordinate traversal after the first
  tile owned by a core;
- tile-count-aware blockDim selection;
- format-specific NDHWC and NCDHW address adapters;
- unchanged legacy and scalar fallbacks for BF16, padding edges, unaligned
  tails, and shapes that exceed the conservative UB budget.

The second generic-pipeline revision adds two routing safeguards:

- small FP32 NDHWC reductions stay on the lower-overhead legacy spatial path;
- NCDHW tiles may produce a non-32-byte output tail. Input rows are still
  copied to UB in aligned spans, contiguous W windows use vector Max, and
  `strideW > 1` windows sample from UB instead of issuing scalar GM reads.
  Cache-line row groups keep tail writes owned by one core.

Host and Kernel exchange the selected strategy through the appended
`strategyId`, `tileOutputW`, `tileChannel`, `tileInputW`, `tilesPerCore`, and
`bufferNum` fields in `MaxPool3dTilingData`.

The next generic-pipeline revision adds an NDHWC slab strategy:

- small-channel and non-aligned-channel inputs are packed once into
  32-byte-aligned UB rows, then reduced with a vector body plus scalar channel
  tail instead of repeatedly reading individual values from GM;
- large NDHWC workloads use D/H/W output slabs so neighboring output windows
  reuse the same input volume already resident in UB;
- the Host searches bounded D/H/W tile candidates under a 32 KiB input and
  output slot budget, while the Kernel consumes the selected slab dimensions
  from tiling data;
- small aligned workloads keep their previous route, so the Case 01
  low-overhead safeguard remains active;
- unsupported padding edges, BF16, or slab shapes that exceed the UB budget
  still fall back to the established paths.

The main regression targets for this revision are:

| Case | Expected route |
|---|---|
| `case_001_ndhwc_float32_c16` | existing low-overhead path |
| `case_005_ndhwc_float16_batch8` | aligned UB slab with small-channel handling |
| `case_010_ndhwc_float16_stress` | multi-dimensional input-volume reuse |
| `case_011_ndhwc_float32_non_aligned` | packed channel body plus scalar tail |

The slab ABI appends `tileOutputD`, `tileOutputH`, `tileInputD`, `tileInputH`,
`paddedChannel`, and `channelBody` to `MaxPool3dTilingData`.

## Server Build

Copy this directory to the pooling collection:

```text
<ops-nn>/pooling/max_pool3d
```

Clean stale discovery output and build only this project:

```bash
cd /mnt/workspace/gitCode/cann/ops-nn
rm -rf build build_out
bash build.sh --pkg --soc=ascend910b \
  --vendor_name=custom --ops=max_pool3d
```

Before waiting for the full package, confirm discovery:

```bash
grep -n "OP_NAME;max_pool3d" build/tmp/ops_config.txt
```

The expected result is one matching line. If it is absent, the parent
repository has not traversed `pooling/max_pool3d/op_host/CMakeLists.txt`.

## Runtime Correctness Example

After installing the generated package, run:

```bash
cd pooling/max_pool3d/examples
chmod +x run_cases.sh
./run_cases.sh --list
./run_cases.sh --case case_001_ndhwc_float32_c16
./run_cases.sh
```

`--case` runs one selected case. With no argument, all fourteen cases from
`算子case.xlsx` run sequentially:

```text
case_001_ndhwc_float32_c16
case_002_ndhwc_float16_c32
case_003_ndhwc_bfloat16_c32
case_004_ncdhw_float32
case_005_ndhwc_float16_batch8
case_006_ndhwc_float32_medium
case_007_ndhwc_float16_typical
case_008_ndhwc_float32_large_hw
case_009_ndhwc_float16_large_d
case_010_ndhwc_float16_stress
case_011_ndhwc_float32_non_aligned
case_012_ncdhw_float32_asymmetric
case_013_ncdhw_float32_dilation
case_014_ncdhw_float32_calculated
```

Each case prints its resolved input/output shape, output values, CPU golden,
and the first mismatch when accuracy fails. Full success is:

```text
[Success] All selected MaxPool3d cases passed.
```

For profiling after correctness has already passed, skip the expensive CPU
reference while retaining device execution and ACL error checks:

```bash
./run_cases.sh --case case_010_ndhwc_float16_stress --no-check
```

`case_014_ncdhw_float32_calculated` uses explicit symmetric pads
`[1, 1, 1, 1, 1, 1]`.

## Local Structural Check

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass `
  -File D:\算子开发\max_pool3d\tests\static_check_project.ps1
```

The original direct-call source remains at
`D:\算子开发\MaxPool3D\max_pool_3d_V14_1.cpp` and is checked by SHA256.
