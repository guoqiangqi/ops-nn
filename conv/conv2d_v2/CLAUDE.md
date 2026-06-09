# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build

Build from the repo root (`/home/hanrui/workspaces/wfq/ops-nn`), not from this directory:

```bash
# Full ophost build (JIT mode)
cd /home/hanrui/workspaces/wfq/ops-nn && bash build.sh --ophost --soc=ascend950

# Build with unit tests
bash build.sh --ophost --soc=ascend950 -u

# Build a package
bash build.sh --pkg --soc=ascend950

# CI local build (ophost + utest + smoke)
bash scripts/ci/local_build.sh --jit -u -s
```

The `--soc` flag maps to architecture: `ascend950` → NPU arch `DAV_3510` (also called `arch35` in kernel code).

## Testing

Three UT categories, all controlled via the ops-nn root build system:

- **op_kernel UT**: Ascend C kernel tests, compiled with device-specific flags (e.g., `-DDTYPE_X=half -DDTYPE_FILTER=half -DDTYPE_Y=half`). Uses Google Test.
- **op_tiling UT**: Host-side tiling logic tests.
- **op_graph UT**: Graph-level fusion pass tests.

Test inputs use Python scripts in `tests/assets/input.py` and `tests/assets/golden.py` to generate test data and reference outputs.

To run only this op's tests:
```bash
cd /home/hanrui/workspaces/wfq/ops-nn && bash build.sh --ophost --soc=ascend950 -u
# Then execute the built test binary from build/
```

## Architecture

This is a CANN Ascend operator implementing 2D convolution for the Ascend 950 (arch35 / DAV_3510 NPU). It's structured in three layers:

### op_graph — Graph compiler integration
- `conv2d_v2_proto.h`: Operator IR registration via `REG_OP(Conv2DV2)` — defines inputs, outputs, attributes, supported data types/formats, and dimension constraints.
- `fusion_pass/conv2d_to_conv2dv2_fusion_pass.cpp`: Graph-level fusion pass that converts standard `Conv2D` nodes to `Conv2DV2` nodes during graph optimization.

### op_host — Host-side operator logic
- `conv2d_v2_def.cpp`: Op definition (`OP_ADD(Conv2DV2)`), maps each platform to its supported type/format combinations, and configures AI Core compile flags.
- `op_tiling/`: Tiling computation that runs on the CPU host. Determines how to split the convolution across multiple NPU cores. Key files:
  - `conv2d_v2_tiling.cpp` / `conv2d_v2_tiling.h`: Tiling entry point and tiling data struct definition (`Conv2DTilingData`). The tiling data struct is shared between host and kernel.
  - `arch35/conv2d_v2_base_tiling.*`: Core tiling algorithm for arch35 (Ascend 950) — computes L1/L0 buffer split, ping-pong strategy, etc.
  - `arch35/conv2d_v2_base_tiling_tilingkey.cpp`: Tiling key logic that selects the optimal tiling template parameters.
  - `arch35/conv2d_v2_tuning_tiling.cpp`: Tuning/tuning-based tiling for performance.
  - `conv2d_v2_mdc_tiling.cpp`: Multi-core distribution tiling.

### op_kernel — Device-side Ascend C kernel
- `conv2d_v2.cpp`: Kernel entry point — a template-heavy `__global__ __aicore__` function that instantiates `Conv2dBase` or `GroupConv2d` based on compile-time flags (`FORMAT_X`, `FORMAT_FILTER`, `DTYPE_X`, etc.) and tiling key parameters. Supports NCHW and NHWC formats, plus fractal weight layouts (`FRACTAL_Z`, `FRACTAL_Z_C04`).
- `arch35/conv2d_v2.h`: `Conv2dBase` class — main 2D convolution kernel implementation with `Conv2DV1Param` template parameters controlling tiling strategy.
- `arch35/conv2d_v2_group.h`: `GroupConv2d` class — extends `Conv2dBase` for grouped convolution.
- `arch35/conv2d_v2_api.h` / `conv2d_v2_api_impl.h`: API layer that dispatches to DMA and compute instruction implementations.
- `arch35/conv2d_v2_*_impl.h`: Instruction-level implementations (DMA data movement, C04 compute, weight UB transpose, etc.).

### Key design notes
- The kernel uses compile-time polymorphism extensively: data types, formats, and tiling strategies are all template parameters rather than runtime decisions. The build system compiles multiple specialized kernel variants.
- Tiling data (`Conv2DTilingData`) bridges host and kernel — the host's tiling function computes buffer sizes and split dimensions; the kernel reads them via `GET_TILING_DATA`.
- The `add_modules_sources` CMake function (in `op_host/CMakeLists.txt`) pulls in shared conv infrastructure from sibling ops (`convolution_forward`, `conv3d_v2`) as dependencies.
- `conv2d_v2_proto.h` and `conv2d_v2_def.cpp` must stay in sync — the proto defines the IR-facing interface, while the def maps it to specific AI Core configurations per architecture.
