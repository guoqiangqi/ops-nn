# GLU Kernel Direct Test (UT)

Kernel-level unit test for GLU operator using Ascend C Kernel direct invocation.

## Overview

This test validates the GLU (Gated Linear Unit) kernel implementation across three TilingKey strategies:
- **TilingKey=1 (SingleShape)**: Small data, single core processing
- **TilingKey=2 (SmallShape)**: Medium data, multi-group processing
- **TilingKey=3 (BigShape)**: Large data, distributed processing

## Directory Structure

```
kernel_direct_test/
├── glu_kernel_ut.asc       # Main kernel implementation (all 3 TilingKeys)
├── data_utils.h            # File I/O utilities
├── CMakeLists.txt          # Build configuration
├── run_test.sh             # Automated build and test script
├── scripts/
│   ├── gen_data.py         # Generate test data and golden reference
│   └── verify_result.py    # Verify kernel output against golden
├── input/                  # Generated input data (created by gen_data.py)
│   └── input.bin
└── output/                 # Kernel output and golden reference
    ├── output.bin          # Kernel output (created by kernel)
    └── golden.bin          # Golden reference (created by gen_data.py)
```

## Prerequisites

- Ascend910B NPU (dav-2201)
- CANN toolkit installed
- Python 3.6+ with NumPy

## Quick Start

### Automated Test (Recommended)

```bash
# Set CANN environment
source $ASCEND_HOME_PATH/set_env.sh

# Run all steps (generate data, build, execute, verify)
./run_test.sh
```

### Manual Steps

```bash
# 1. Set CANN environment
source $ASCEND_HOME_PATH/set_env.sh

# 2. Generate test data
python3 scripts/gen_data.py

# 3. Build
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j
cd ..

# 4. Run kernel on NPU
cd build
./glu_kernel_ut
cd ..

# 5. Verify results
python3 scripts/verify_result.py output/output.bin output/golden.bin
```

## Test Configuration

### Current Test Case (TilingKey=1)

```cpp
batch = 8
hidden_size = 512
input_shape = [8, 1024]   // 2 * hidden_size
output_shape = [8, 512]
dtype = float16
```

### Modifying Test Parameters

Edit `glu_kernel_ut.asc` main() function:

```cpp
// Change batch size and hidden_size
const int64_t batch = 16;          // Modify batch
const int64_t hidden_size = 1024;  // Modify hidden_size

// Change TilingKey
tilingData.tilingKey = 2;  // 1=SingleShape, 2=SmallShape, 3=BigShape
```

Also update `scripts/gen_data.py`:

```python
batch = 16
hidden_size = 1024
```

## TilingKey Selection Guide

| TilingKey | Use Case | Characteristics |
|-----------|----------|-----------------|
| 1 (SingleShape) | Small data | Single core, simple processing |
| 2 (SmallShape) | Medium data | Multi-group, aligned/non-aligned handling |
| 3 (BigShape) | Large data | Multi-core distributed processing |

## Verification

The test uses the following precision thresholds:

```python
rtol = 1e-3  # Relative tolerance
atol = 1e-4  # Absolute tolerance
```

Pass criteria: `abs_error <= atol` OR `rel_error <= rtol`

## Troubleshooting

### Build Errors

**Error**: `ASCEND_HOME_PATH environment variable is not set`
```bash
source $ASCEND_HOME_PATH/set_env.sh
```

**Error**: `Cannot find acl/acl.h`
```bash
# Check CANN installation
ls $ASCEND_HOME_PATH/include/acl/acl.h
```

### Runtime Errors

**Error**: `Kernel execution failed`
- Check NPU availability: `npu-smi info`
- Check device permissions
- Review kernel logs

**Error**: `Verification failed`
- Check precision thresholds in `verify_result.py`
- Review error statistics in verification output
- Inspect worst-case errors

### Data Generation Errors

**Error**: `ModuleNotFoundError: No module named 'numpy'`
```bash
pip3 install numpy
```

## Implementation Details

### Kernel Structure

Each TilingKey implementation follows the pattern:
1. **Init**: Setup global tensors, calculate offsets
2. **Process**: Main processing loop
3. **CopyIn**: GM → UB data transfer
4. **ComputeSigmoidAndMul**: GLU computation (sigmoid + multiply)
5. **CopyOut**: UB → GM data transfer

### Memory Layout

```
Input (GM):  [batch, 2*hidden_size]
             └─ x1: [batch, hidden_size]
             └─ x2: [batch, hidden_size]

Output (GM): [batch, hidden_size]
             └─ y = x1 * sigmoid(x2)
```

### Synchronization

- `PipeBarrier<PIPE_MTE2>()`: Wait for data copy in
- `PipeBarrier<PIPE_V>()`: Wait for vector computation
- `PipeBarrier<PIPE_MTE3>()`: Wait for data copy out

## Performance Notes

- **SingleShape**: Best for small data, minimal overhead
- **SmallShape**: Handles alignment issues, suitable for medium data
- **BigShape**: Maximizes parallelism for large data

## References

- GLU Paper: "Language Modeling with Gated Convolutional Networks" (Dauphin et al., 2017)
- Ascend C Programming Guide: `$ASCEND_HOME_PATH/docs`
- Kernel Implementation: `glu/op_kernel/glu_*.h`

## License

Copyright (c) 2025 Huawei Technologies Co., Ltd.
Licensed under CANN Open Software License Agreement Version 2.0.
