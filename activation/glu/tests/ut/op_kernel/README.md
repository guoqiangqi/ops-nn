# GLU Kernel UT (Ascend950 Only)

Kernel-side unit tests for the GLU operator, targeting Ascend950 architecture.

## Overview

This directory contains Kernel-side UT that directly tests the GLU kernel implementation for Ascend950 (arch35). The tests cover:

- **TilingKey=1 (SingleShape)**: Basic functionality with small shapes
- **TilingKey=2 (SmallShape)**: Medium shapes with double buffer
- **TilingKey=3 (BigShape)**: Large shapes with multi-core processing
- **Data types**: float16, bfloat16
- **Boundary cases**: Edge values, small shapes

## Test Coverage

| Test Case | TilingKey | Data Type | Shape | Description |
|-----------|-----------|-----------|-------|-------------|
| SingleShape_Float16_BasicShape | 1 | float16 | 128 | Basic single-shape processing |
| SmallShape_BFloat16_MediumShape | 2 | bfloat16 | 512 | Medium shape with double buffer |
| BigShape_Float16_LargeShape | 3 | float16 | 2048 | Large shape with multi-core |
| Boundary_SmallShape_EdgeCase | 1 | float16 | 32 | Boundary test with edge values |

## Prerequisites

- CANN toolkit installed (Ascend950 support)
- GTest library installed
- NPU device available (Ascend950)

```bash
# Install GTest (if not already installed)
sudo apt-get install libgtest-dev
```

## Build and Run

### Quick Start

```bash
# Set CANN environment
source ${ASCEND_HOME_PATH}/set_env.sh

# Build and run
./build_and_run.sh
```

### Manual Build

```bash
# Set CANN environment
source ${ASCEND_HOME_PATH}/set_env.sh

# Create build directory
mkdir -p build && cd build

# Configure
cmake .. -DASCEND_HOME_PATH=$ASCEND_HOME_PATH

# Build
make -j

# Run tests
./test_glu_kernel
```

## Test Structure

```
test_glu_kernel.cpp
├── GluKernelTest (Test Fixture)
│   ├── SetUp()    - Initialize ACL, device, stream
│   └── TearDown() - Cleanup resources
├── Helper Functions
│   ├── Sigmoid()         - CPU sigmoid implementation
│   ├── GluCpuGolden()    - CPU golden reference
│   └── CompareResults()  - Result verification
└── Test Cases
    ├── SingleShape_Float16_BasicShape
    ├── SmallShape_BFloat16_MediumShape
    ├── BigShape_Float16_LargeShape
    └── Boundary_SmallShape_EdgeCase
```

## Implementation Details

### TilingData Configuration

Each test configures `GluTilingDataArch35` with appropriate parameters:

- `tilingKey`: Selects the kernel implementation branch (1/2/3)
- `splitSize`: Size of each split dimension
- `group`: Number of groups to process
- `realCoreNum`: Number of AI Cores to use
- `isDoubleBuffer`: Enable/disable double buffering

### Precision Tolerance

- **float16**: rtol=1e-3, atol=1e-4
- **bfloat16**: rtol=1e-2, atol=1e-3 (relaxed due to lower precision)

## Troubleshooting

### Build Errors

1. **ASCEND_HOME_PATH not set**
   ```bash
   source ${ASCEND_HOME_PATH}/set_env.sh
   ```

2. **GTest not found**
   ```bash
   sudo apt-get install libgtest-dev
   ```

3. **ACL libraries not found**
   - Verify CANN installation
   - Check `${ASCEND_HOME_PATH}/lib64` exists

### Runtime Errors

1. **No NPU device**
   - Ensure Ascend950 device is available
   - Check `npu-smi info`

2. **Kernel launch failed**
   - Verify operator is installed: `ls ${ASCEND_HOME_PATH}/opp/vendors/custom/op_impl/ai_core/tbe/kernel/config/ascend950/`
   - Rebuild and reinstall operator if needed

3. **Precision mismatch**
   - Check input data range
   - Verify TilingData configuration
   - Compare with CPU golden reference

## Notes

- **Ascend950 only**: These tests are specifically for Ascend950 architecture (arch35)
- **NPU required**: Tests must run on actual NPU hardware, not CPU simulation
- **Kernel binary**: Requires compiled kernel binary to be installed in CANN

## Related Files

- `test_glu_kernel.cpp`: Main test implementation
- `CMakeLists.txt`: Build configuration
- `build_and_run.sh`: Automated build and test script
- `../../../op_kernel/arch35/glu_impl.hpp`: Kernel implementation
- `../../../op_kernel/arch35/glu_tilingdata.h`: TilingData structure

## References

- GLU Operator Design: `../../../docs/`
- Kernel Implementation: `../../../op_kernel/`
- Kernel Direct-Call Tests: `../../../kernel_ut_950/`
