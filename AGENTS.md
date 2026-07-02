# AGENTS.md - ops-nn Repository Guide

## Repository Overview

ops-nn is CANN's neural network operator library for Ascend NPU. Operators are organized by category (`activation/`, `matmul/`, `loss/`, etc.) under the repo root, plus `experimental/` for community contributions.

## Quick Build

**Prerequisite**: Source the CANN environment first — every build/run needs this:
```bash
source ${ASCEND_HOME}/cann/set_env.sh
```

**Build a single operator** (standard custom package):
```bash
bash build.sh --pkg --soc=ascend950 --ops=${op_name} -j8
```
Output: `build_out/cann-ops-nn-custom_linux-x86_64.run`

**Install and activate custom operator**:
```bash
./build_out/cann-ops-nn-custom_linux-x86_64.run --install-path=${ASCEND_HOME} --quiet
source ${ASCEND_HOME}/vendors/custom_nn/bin/set_env.bash
```

**Key flags**: `--pkg` (kernel bin included), `--jit` (no kernel bin — graph JIT), `--opkernel` (device binary only), `-u` (build and run UTs), `--noexec` (build UTs without running), `--genop=activation/gelu` (scaffold new operator). Use `bash build.sh --pkg --help` for full options.

## SoC → Architecture Directory Mapping

| --soc value | Arch dir | Notes |
|---|---|---|
| `ascend950`, `ascend350` | `arch35/` | Ascend C MicroAPI |
| `ascend910b`, `ascend310p`, `ascend910_93` | `arch22/` | |
| `kirinx90`, `kirin9030` | (varies) | |

The arch dir appears in: `op_host/`, `op_kernel/`, and tiling subdirectories.

## Operator Directory Structure

Operators live under `<category>/<op_name>/`. The CMakeLists.txt at the operator root calls `add_modules_sources()` which wires everything together:

```cmake
set(SUPPORT_COMPUTE_UNIT "ascend950" "mc62cm12a")
set(SUPPORT_TILING_DIR "arch35" "arch35")
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE gelu ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR}
    DISABLE_IN_OPP TRUE)
```

Key subdirectories:
- `op_host/` — `*_def.cpp`, `*_tiling.cpp`, `*_infershape.cpp`; arch-specific tiling in `op_host/arch<n>/`
- `op_kernel/arch<n>/` — `*.h`, `*.cpp` (Ascend C kernel code)
- `op_graph/` — graph-mode proto/fusion pass
- `op_api/` — aclnn API wrappers (for some operators)
- `examples/` — standalone test programs
- `tests/ut/` — unit tests

When adding a new operator, write the kernel under `op_kernel/arch35/` (for ascend950).

## Testing (ttk)

ttk repo is at `/home/j00825318/ops-test-kit`. Run after sourcing both CANN and custom operator env:
```bash
cd /home/j00825318/ops-test-kit
PYTHONPATH=$(pwd):$PYTHONPATH TTK_DISABLE_BUILTIN=0 python3 -m ttk kernel \
  -i examples/case_store/kernel/${op}.csv -t ${testcase_name}
```
Passing means `DYN_GOLD: 100%,100%`. `PRECISION_STATUS: FAIL` means the kernel has a precision bug.

## Code Style

- C++17 required by CMakeLists.txt
- clang-format v16.0.0 via `.clang-format`; run `pre-commit run --all-files` before committing
- Kernel code uses Ascend C; no external C++ libraries on device side

## Operator Categories

Defined in `cmake/variables.cmake:12`: `matmul`, `conv`, `activation`, `foreach`, `hash`, `vfusion`, `index`, `loss`, `norm`, `optim`, `pooling`, `quant`, `rnn`, `control`. Each is a top-level directory containing operators.

## Community Contributions (`experimental/`)

Contributed operators go under `experimental/<category>/<op_name>/`. These use the simplified `add_sources()` cmake macro (PyTorch extension path, per `CONTRIBUTING.md`). Build with `--experimental` flag.

## FP32 Precision Issues

If FP32 input fails but FP16/BF16 passes: check that `Cast<float, bfloat16_t>` uses `float` as source type (not template `T`). FP32 path often needs intermediate BF16 conversion before the final output.

## Common Pitfalls

1. **`INVALID_TILING`**: Some dtype + scaleAlg combinations are unsupported; verify supported combos in the tiling implementation
2. **Build timeout**: Large operators need extended timeout (600000ms)
3. **ttk not found**: Must set `PYTHONPATH` to ops-test-kit root directory
4. **Wrong arch directory**: Each SoC has separate kernel/tiling implementations; check both `arch35/` and `arch22/`
5. **Debug mode incompatibilities**: `--build-type=Debug` cannot be combined with `--mssanitizer`, `--oom`, or `--dump_cce`
6. **Single-operator constraint**: `--kernel_template_input` only works with a single operator (no comma-separated list)
7. **Env not sourced**: Common failure — always `source set_env.bash` after installing or switching operators