# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

This is **ops-nn**, a CANN (Compute Architecture for Neural Networks) operator library for Huawei Ascend NPUs. It provides high-level neural network operators (matmul, activation, normalization, etc.) implemented using AscendC.

## Common Development Commands

All commands should be run from the repository root directory.

### Building Operators

```bash
# Build a single operator package (with kernel binary)
bash build.sh --pkg --soc=ascend910b --ops=op_name -j16

# Build multiple operators
bash build.sh --pkg --soc=ascend910b --ops=op1,op2,op3 -j16

# Build custom operator package (experimental)
bash build.sh --pkg --soc=ascend910b --ops=op_name --experimental -j16

# Build kernel binary only (no package)
bash build.sh --opkernel --soc=ascend910b --ops=op_name -j16

# Build with debug mode (host side)
bash build.sh --pkg --soc=ascend910b --ops=op_name --build-type=Debug -j16

# Build with OOM mode (kernel debug)
bash build.sh --pkg --soc=ascend910b --ops=op_name --oom -j16
```

Supported SoC values: `ascend910b`, `ascend950`, `ascend310p`, `ascend031`, `ascend035`, `ascend310b`, `ascend910_93`, `ascend910`, `mc62cm12a`, `kirinx90`, `kirin9030`

### Installing and Running

```bash
# Install the built operator package
./build_out/cann-ops-nn-*linux*.run

# Set environment variable for custom operators
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib:${LD_LIBRARY_PATH}

# Run operator example (eager mode with custom package)
bash build.sh --run_example op_name eager cust --vendor_name=custom

# Run operator example (graph mode)
bash build.sh --run_example op_name graph
```

### Testing

```bash
# Build and run all unit tests
bash build.sh -u

# Build and run specific UT (ophost/opgraph/opapi/opkernel)
bash build.sh --ophost -u
bash build.sh --opgraph -u
bash build.sh --opapi -u

# Build UT without execution (compile only)
bash build.sh -u --noexec

# Build with ASAN (Address Sanitizer)
bash build.sh -u --asan
```

### Creating New Operators

```bash
# Create new AI Core operator directory structure
bash build.sh --genop=op_class/op_name

# Create new AI CPU operator directory structure
bash build.sh --genop_aicpu=op_class/op_name

# Example: create a new activation operator
bash build.sh --genop=activation/my_new_activation
```

### Cleaning Build Artifacts

```bash
# Clean build artifacts only
bash build.sh --make_clean

# Clean all build artifacts and related files
bash build.sh --make_clean_all
```

## High-Level Code Architecture

### Operator Directory Structure

Each operator follows a standardized structure:

```
${op_class}/${op_name}/                    # e.g., norm/add_rms_norm_dynamic_mx_quant
├── op_host/                               # Host-side implementation (CPU)
│   ├── ${op_name}_def.cpp                 # Operator definition (inputs, outputs, dtypes)
│   ├── ${op_name}_tiling.cpp              # Tiling logic (data partitioning strategy)
│   ├── ${op_name}_infershape.cpp          # Shape inference
│   └── op_api/                            # ACLNN API implementation (optional)
├── op_kernel/                             # Device-side kernel (NPU)
│   ├── ${op_name}.cpp                     # Kernel entry point and orchestration
│   ├── ${op_name}.h                       # Kernel implementation (core logic)
│   ├── ${op_name}_tiling_data.h           # Tiling data structure (host->device)
│   └── ${op_name}_tiling_key.h            # Tiling key definitions
├── op_graph/                              # Graph mode adaptation (optional)
├── tests/                                 # Test cases
│   └── ut/                                # Unit tests (tiling, kernel, aclnn)
├── examples/                              # Usage examples
│   └── test_aclnn_${op_name}.cpp          # ACLNN API usage example
├── docs/                                  # Operator documentation
├── CMakeLists.txt                         # Build configuration
└── README.md                              # Operator description
```

### Key Architectural Concepts

1. **Tiling**: NPU AI Core has limited on-chip memory (UB - Unified Buffer). Input tensors must be partitioned into tiles that fit in UB. The tiling algorithm runs on host (CPU) and determines:
   - How data is partitioned across multiple AIV cores
   - Tile sizes for each computation stage
   - Data transfer scheduling

2. **TilingData**: Structure passed from host to device containing tiling parameters. Defined in `${op_name}_tiling_data.h`, computed in `${op_name}_tiling.cpp`.

3. **TilingKey**: Identifies different implementation variants within a single kernel. Used for selecting algorithms based on input characteristics.

4. **Kernel Pipeline**: Typical AscendC kernel follows Init → CopyIn → Compute → CopyOut flow:
   - Uses `TQue` (queues) for data transfer between Global Memory and Local Memory (UB/L1)
   - Uses `TBuf` for temporary buffers in UB
   - Uses `EnQue`/`DeQue` for synchronization
   - Vector operations require 32-byte aligned base addresses

5. **API Layers**:
   - `op_host`: Operator definition, tiling, infershape
   - `op_kernel`: NPU kernel implementation
   - `op_api`: ACLNN (PyTorch-like) high-level API
   - `op_graph`: GE (Graph Engine) adapter for graph mode

### Build System Flow

The build system (`build.sh` + CMake) handles:
1. **Tiling compilation**: Compiles `${op_name}_tiling.cpp` into host-side library
2. **Kernel compilation**: Uses Bisheng compiler to compile AscendC code to NPU binary
3. **API generation**: Generates ACLNN API from operator definitions
4. **Packaging**: Creates `.run` installer package

### Memory Alignment Constraints

Most NPU APIs require **32-byte aligned** base addresses:
- `DataCopy` operations
- Vector operations (Add, Mul, etc.)
- Tensor addresses in UB

Always use `Align()` or ensure tensor shapes are aligned to 32 bytes.

### Common Macros and Utilities

- `OP_CHECK_NULL_WITH_CONTEXT(context, ptr)`: Null pointer check
- `OP_CHECK_IF(condition, log, action)`: Conditional check with logging
- `IMPL_OP_OPTILING(op_name)`: Register tiling function
- `IMPL_OP(op_name)`: Register kernel

### Testing Structure

Unit tests are located in `tests/ut/`:
- `op_host/`: Tiling and infershape tests
- `op_kernel/`: Kernel precision tests
- `op_api/`: ACLNN API tests
- `op_graph/`: Graph fusion pass tests

Test files use GoogleTest framework.

### Environment Variables

Key variables used by the build system:
- `ASCEND_HOME_PATH`: CANN installation path (e.g., `/usr/local/Ascend/ascend-toolkit/latest`)
- `ASCEND_OPP_PATH`: OPP (Operator Package) path
- `LD_LIBRARY_PATH`: Must include `${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib` for custom operators

### Performance Profiling

```bash
# Generate executable first
bash build.sh --run_example op_name eager cust --vendor_name=custom

# Run msprof for performance data
cd build/
msprof --application="./test_aclnn_op_name"
```

### Debugging

- **printf**: Print scalar values from kernel (use `AscendC::PRINTF`)
- **DumpTensor**: Dump tensor content for precision debugging (use `DumpTensor(tensor, id, count)`)
- **OOM mode**: Build with `--oom` for detailed error messages
- **Simulator**: Use `--simulator` flag for CANN Simulator (Ascend 950PR/950DT/KirinX90)

## Creating New Operator Classifications

If adding a new `${op_class}` directory:
1. Create the directory at repository root
2. Add `${op_class}` to `cmake/variables.cmake` in `OP_CATEGORY_LIST`
3. Create `${op_class}/CMakeLists.txt` following existing patterns
