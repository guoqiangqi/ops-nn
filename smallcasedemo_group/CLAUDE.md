# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Run

```bash
mkdir -p build && cd build
source /home/hanrui/workspaces/cann-9.0.0/bin/setenv.bash
cmake .. -DASC_DIR=/home/hanrui/workspaces/cann-9.0.0/lib64/cmake
make -j$(nproc)
```

Binary: `build/conv2d_small`

```
Usage: ./build/conv2d_small <case_index> <input_dir> <output_dir> [--fp16] [--parallelism]
```

## Test

```bash
./run_all_cases.sh [build_dir]
```

Runs INT8 cases (0,2-5,7-11) + FP16 cases (0,1,3). Skips cases whose L1 fullload exceeds 512KB. Requires `numpy` and `torch`. Test data is generated under `testdata/`.

## Architecture

- **Target**: NPU Atlas A5 (DAV-3510), compiled with `--npu-arch=dav-3510`
- **Language**: AscendC — `.asc` files contain both C++ host code and `__aicore__` device code
- **Tiling**: All tiling is `constexpr`, computed at C++ compile time. `op_host/conv2d_tiling.cpp` exists only for CMake linkage. The active tiling representation is the flat `Conv2DTilingData` struct (ops-nn compatible); the nested `Conv2DOpsTiling` struct is the legacy form.

### Kernel modes (4 variants, case-dispatch via switch on `workspace[0]`)

| Flag | Kernel entry | Mode |
|------|-------------|------|
| *(none)* | `conv2d_small_kernel` | INT8→FP16, fullload L1 |
| `--fp16` | `conv2d_small_kernel_fp16` | FP16→FP16, fullload L1 |
| `--parallelism` | `conv2d_small_kernel_parallelism` | INT8→FP16, L1 cin-split |
| `--fp16 --parallelism` | `conv2d_small_kernel_fp16_parallelism` | FP16→FP16, L1 cin-split |

Each kernel is a generated switch over template instantiations of either `Conv2dSmallKernel<Mode>` (fullload, in `op_kernel/conv2d_kernel.h`) or `Conv2dSmallKernelParallelism<Mode>` (cin-split, in `op_kernel/conv2d_small_kernel_parallelism.h`).

### Data layout

- Input: NCHW int8/half
- Weight: FractalZ (`nchw_to_fz` from `../format_transdata.py`) — `[K1, N1, N0, K0]`
- INT8 bias: int32 `[cout]`, scale: uint64 `[cout]` (masked fp32 in low 32 bits)
- FP16 bias: half `[cout]`, scale: dummy (unused)
- Output: NCHW half

### Key constants

- `CUBE_K0_INT8 = 32`, `CUBE_K0_FP16 = 16`, `CUBE_N0 = 16`, `CUBE_M0 = 16`
- Fixpipe scalar quant constraint: `chunk M × N ≤ 16384` elements (`ComputeHoL0`)
- L1 fullload limit: ~512KB; beyond that use L1 cin-split (parallelism kernel)

### Case management

Case params live in `op_host/conv2d_tiling.h`:
- `kCaseParams[13]` — INT8 cases (case 12 = group conv, groups=64)
- `kCaseParamsFp16[6]` — FP16 cases
- Each has corresponding `kTilings[]`, `kFlatTilings[]` arrays

### Repo context

This is one variant in a multi-demo repo (`../`). Sibling dirs include `smallcasedemo/` (baseline), `smallcasedemo_merged/`, variants with L1/B1 double-buffer, and `operators/` (AscendC operator templates). Shared utility: `../format_transdata.py` (FractalZ weight conversion).
