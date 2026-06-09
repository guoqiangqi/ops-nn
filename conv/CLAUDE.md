# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build

All builds run from the repo root (`/home/hanrui/workspaces/wfq/ops-nn`), **not** from this directory:

```bash
# Build host-side operator logic (JIT mode) for Ascend 950
cd /home/hanrui/workspaces/wfq/ops-nn && bash build.sh --ophost --soc=ascend950

# Build only a specific operator (snake_case name, comma-separated)
bash build.sh --ophost --soc=ascend950 --ops=conv2d_v2
# or multiple:
bash build.sh --ophost --soc=ascend950 --ops=conv2d_v2,conv3d_v2

# Build with unit tests (compiles and runs)
bash build.sh --ophost --soc=ascend950 -u

# Build with tests, don't execute binaries
bash build.sh --ophost --soc=ascend950 -u --noexec

# Build debug, disable optimization
bash build.sh --ophost --soc=ascend950 --build-type=Debug -O0

# Build op_graph (fusion passes) or op_kernel (device code)
bash build.sh --opgraph --soc=ascend950
bash build.sh --opkernel --soc=ascend950

# Package build
bash build.sh --pkg --soc=ascend950
```

SOC-to-architecture mapping: `ascend950` → `DAV_3510` (aka `arch35` in kernel code), `ascend910b`/`ascend910_93` → `DAV_2201`.

## Architecture

All conv operators share a **three-layer architecture**:

### op_graph — Graph compiler integration
Registers the operator IR via `REG_OP(...)`, defining inputs, outputs, and attributes. Contains fusion passes that transform standard IR nodes (e.g., `Conv2D`) into vendor-specific optimized nodes (e.g., `Conv2DV2`) during graph optimization.

### op_host — Host-side operator logic
Operator definition (`OP_ADD(...)`) maps each platform to supported type/format combinations. Tiling algorithms run on the CPU host to determine how to split a convolution across multiple NPU cores. `add_modules_sources()` in `op_host/CMakeLists.txt` declares inter-operator dependencies (e.g., `conv2d_v2` depends on `convolution_forward`).

### op_kernel — Device-side Ascend C kernel
Template-heavy `__global__ __aicore__` functions. Data types, formats, and tiling strategies are all compile-time template parameters — the build system compiles specialized variants. The tiling data struct bridges host and kernel: the host computes buffer sizes, the kernel reads them via `GET_TILING_DATA`.

### Standard operator directory layout

```
${op_name}/
  op_graph/         # REG_OP + fusion passes
  op_host/          # OP_ADD + tiling algorithms (+ config/ for JSON KB configs)
  op_kernel/        # Ascend C kernel (arch35/ for Ascend 950)
  tests/ut/         # Unit tests (op_host/, op_kernel/, op_tiling/, op_graph/)
  tests/assets/     # Test data generators (input.py, golden.py)
  examples/         # Example usage via aclnn API
```

### shared conv infrastructure (`common/`)

`common/` provides reusable code shared across multiple conv operators:

- `common/op_kernel/arch35/` — Shared kernel templates: instruction-level implementations (`conv_instr_*_impl.h`), iteration strategies (`conv_iterate_*_impl.h`), tiling key logic (`conv_tilingkey.h`), and utility headers.
- `common/op_host/op_tiling/` — Shared host-side tiling utilities: platform utility functions, math utilities, cube tiling, and tiling template registry.
- `common/op_graph/fusion_pass/` — Shared graph fusion passes.
- `common/tests/` — Shared test utilities.

### operator family relationships

Conv operators often form matched pairs (forward + backward) and share infrastructure:

- `convolution_forward` / `convolution_backward` — General forward/backward conv (1D/2D/3D). These are the legacy workhorses; V2 operators depend on them.
- `conv2d_v2` / `conv3d_v2` — Optimized 2D/3D forward convolution (V2).
- `conv3d_backprop_filter_v2` / `conv3d_backprop_input_v2` — 3D backpropagation variants.
- `conv3d_transpose_v2` — 3D transposed (deconvolution).
- `deformable_conv2d` / `deformable_offsets` / `deformable_offsets_grad` — Deformable convolution family.
- `extend_conv2d` / `extend_conv_transpose` — Extended convolution variants.
- `quant_conv3d` — Quantized 3D convolution.

When modifying a V2 operator, check whether sibling operators share the same pattern (tiling, fusion, kernel structure) and need the same change.

## Testing

Three UT categories, all using Google Test:

- **op_host UT** — Host-side operator definition and infershape tests.
- **op_tiling UT** — Tiling algorithm tests (host-side).
- **op_kernel UT** — Kernel tests compiled with device-specific flags (e.g., `-DDTYPE_X=half`). Test data comes from `tests/assets/input.py` and `golden.py`.
- **op_graph UT** — Fusion pass and graph-level tests.

System tests (ST) live in `convolution_forward/tests/st/` and `convolution_backward/tests/st/`, using Python executor scripts.

## Code conventions

- C++17 standard.
- Pre-commit hooks: clang-format (C++), ruff (Python), codespell (spelling), OAT compliance.
- New operator scaffolding: `bash build.sh --genop=conv/op_name` from the repo root.
- Operator registration files (`*_proto.h` and `*_def.cpp`) must stay in sync — the proto defines the IR interface, the def maps it to AI Core configurations per architecture.
