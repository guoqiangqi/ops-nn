# AGENTS.md — smallcasedemo_group

## Build & Run

```bash
# Build (requires AscendC toolchain + Cann 9.0.0)
mkdir -p build && cd build
source /home/hanrui/workspaces/cann-9.0.0/bin/setenv.bash
cmake .. -DASC_DIR=/home/hanrui/workspaces/cann-9.0.0/lib64/cmake
make -j$(nproc)
```

Binary: `build/conv2d_small`

```
Usage: ./build/conv2d_small <case_index> <input_dir> <output_dir> [--fp16] [--parallelism]
```

## Run Tests

```bash
./run_all_cases.sh [build_dir]   # runs INT8 (cases 0,2-5,7-11) + FP16 (cases 0,1,3)
```

Requires `numpy` and `torch` installed. Test data goes under `testdata/`.

Cases with L1 fullload > 512KB are in the tiling table but skipped by the script.

## Adding a Case

1. Add a `Conv2DParams` entry to `kCaseParams[]` or `kCaseParamsFp16[]` in `op_host/conv2d_tiling.h:293` / `op_host/conv2d_tiling.h:329`
2. Add corresponding `kFlatTilings[]` / `kFlatTilingsFp16[]` entry
3. Add `case N:` in each kernel switch in `conv2d_small.asc` (4 kernel variants: INT8 fullload, FP16 fullload, INT8 parallelism, FP16 parallelism)
4. Update `kNumCases` / `kNumCasesFp16` if they appear (they are implicit from array size)
5. Add case params and golden-generation call to `run_all_cases.sh`

## Architecture

- **Target**: NPU Atlas A5 (DAV-3510), compiled with `--npu-arch=dav-3510`
- **Language**: `.asc` = AscendC (C++ host + `__aicore__` device code in one file)
- **Tiling**: All tiling is `constexpr`, computed at C++ compile time. `conv2d_tiling.cpp` exists only for CMake linkage.
- **Two tiling representations**: nested `Conv2DOpsTiling` (legacy) and flat `Conv2DTilingData` (ops-nn compatible). The flat form is the active one used by kernels.
- **Case dispatch**: Case index passed via `workspace[0]` GM buffer at runtime; also supports `CANNSIM_CASE_IDX` compile-time override.

### Kernel modes

| Flag | Kernel | Mode |
|------|--------|------|
| *(none)* | `conv2d_small_kernel` | INT8→FP16, fullload L1 |
| `--fp16` | `conv2d_small_kernel_fp16` | FP16→FP16, fullload L1 |
| `--parallelism` | `conv2d_small_kernel_parallelism` | INT8→FP16, L1 cin-split |
| `--fp16 --parallelism` | `conv2d_small_kernel_fp16_parallelism` | FP16→FP16, L1 cin-split |

### Data layout

- Input: NCHW int8/half
- Weight: FractalZ (`nchw_to_fz` from `../format_transdata.py`) — `[K1, N1, N0, K0]`
- INT8 bias: int32 `[cout]`, scale: uint64 `[cout]` (masked fp32 in low 32 bits)
- FP16 bias: half `[cout]`, scale: dummy
- Output: NCHW half

### Case indices

- INT8: 0–12 (case 12 = group conv, groups=64)
- FP16: 0–5
- Some INT8 cases (1, 6) exceed 512KB L1; they exist in the tiling array but must not be run.

### Key constants

- `CUBE_K0_INT8 = 32`, `CUBE_K0_FP16 = 16`, `CUBE_N0 = 16`, `CUBE_M0 = 16`
- Fixpipe scalar quant constraint: `chunk M × N ≤ 16384` elements (`ComputeHoL0`)
- L1 fullload limit: ~512KB; beyond that use L1 cin-split (parallelism kernel)

## Repo context

This is one variant in a multi-demo repo (`../`). Sibling dirs:
- `smallcasedemo/` — baseline fullload conv2d
- `smallcasedemo_merged/` — merged INT8+FP16
- `smallcasedemo_al1doublebuffer/` — L1 double-buffer
- `smallcasedemo_al1doublebuffer_bl1_mulblock/` — L1+B1 double-buffer with multi-block weight
- `smallcasedemo_al1doublebuffer_bl1_mulblock_preload/` — above + preload
- `smallcasedemo_group/` — **this dir**, group conv support
- `conv2d_baseline/` — legacy baseline
- `operators/` — AscendC operator templates (e.g. softmax)

Shared utility: `../format_transdata.py` (FractalZ weight conversion).
