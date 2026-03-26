# GLU Kernel UT - Execution Guide

## Complete Test Execution Flow

### Prerequisites Check
```bash
# 1. Check CANN installation
echo $ASCEND_HOME_PATH
# Expected: /usr/local/Ascend/ascend-toolkit/latest

# 2. Check NPU availability
npu-smi info
# Expected: Show NPU device information

# 3. Check Python and NumPy
python3 --version
python3 -c "import numpy; print(numpy.__version__)"
```

### Step-by-Step Execution

#### Step 1: Environment Setup
```bash
# Navigate to test directory
cd /mnt/workspace/gitCode/cann/skills/teams/ascendc-ops-dev-team/glu/tests/ut/op_kernel/kernel_direct_test

# Set CANN environment
source $ASCEND_HOME_PATH/set_env.sh

# Verify environment
echo "ASCEND_HOME_PATH: $ASCEND_HOME_PATH"
echo "LD_LIBRARY_PATH: $LD_LIBRARY_PATH"
```

#### Step 2: Generate Test Data
```bash
# Run data generation script
python3 scripts/gen_data.py

# Expected output:
# === GLU Kernel UT - Data Generation ===
# ✓ Generated test data:
#   Input shape: (8, 1024)
#   Output shape: (8, 512)
#   Input file: ./input/input.bin
#   Golden file: ./output/golden.bin
#   Data type: <class 'numpy.float16'>

# Verify files created
ls -lh input/input.bin output/golden.bin
# Expected: input.bin (16KB), golden.bin (8KB)
```

#### Step 3: Build Kernel
```bash
# Create build directory
mkdir -p build
cd build

# Configure with CMake
cmake .. -DCMAKE_BUILD_TYPE=Release

# Expected output:
# === GLU Kernel UT Configuration ===
# SOC Version: Ascend910B
# Architecture: arch32
# ASCEND_PATH: /usr/local/Ascend/ascend-toolkit/latest

# Build
make -j$(nproc)

# Expected output:
# [ 50%] Building CXX object CMakeFiles/glu_kernel_ut.dir/glu_kernel_ut.asc.o
# [100%] Linking CXX executable glu_kernel_ut
# [100%] Built target glu_kernel_ut

# Verify executable
ls -lh glu_kernel_ut
cd ..
```

#### Step 4: Execute Kernel on NPU
```bash
# Run kernel
cd build
./glu_kernel_ut

# Expected output:
# === GLU Kernel UT - Ascend910B (dav-2201) ===
# ✓ Kernel execution completed
#   Input shape: [8, 1024]
#   Output shape: [8, 512]
#   TilingKey: 1 (SingleShape)

# Verify output file created
ls -lh ../output/output.bin
# Expected: output.bin (8KB)

cd ..
```

#### Step 5: Verify Results
```bash
# Run verification script
python3 scripts/verify_result.py output/output.bin output/golden.bin

# Expected output (if passed):
# === GLU Kernel UT - Verification Results ===
# Shape: (4096,)
# Data type: <class 'numpy.float16'>
#
# Error Statistics:
#   Max absolute error: 1.234567e-04
#   Max relative error: 2.345678e-04
#   Mean absolute error: 5.678901e-05
#   Mean relative error: 1.234567e-04
#
# Tolerance:
#   rtol: 0.001
#   atol: 0.0001
#
# Results:
#   Absolute error check: ✓ PASS
#   Relative error check: ✓ PASS
#
# ==================================================
# ✓ VERIFICATION PASSED
# ==================================================
```

### Automated Execution (Recommended)

```bash
# Run all steps automatically
./run_test.sh

# Expected output:
# === GLU Kernel UT - Build and Run ===
# ✓ CANN environment detected
#   ASCEND_HOME_PATH: /usr/local/Ascend/ascend-toolkit/latest
#
# Step 1: Generating test data...
# ✓ Generated test data
#
# Step 2: Building kernel...
# ✓ Build successful
#
# Step 3: Running kernel on NPU...
# ✓ Kernel execution completed
#
# Step 4: Verifying results...
# ✓ VERIFICATION PASSED
#
# === ALL TESTS PASSED ===
```

## Testing Different Configurations

### Test TilingKey=2 (SmallShape)

1. Edit `glu_kernel_ut.asc` line ~330:
   ```cpp
   tilingData.tilingKey = 2;  // Change from 1 to 2
   tilingData.group = 4;      // Add group configuration
   ```

2. Rebuild and run:
   ```bash
   cd build && make -j && ./glu_kernel_ut && cd ..
   python3 scripts/verify_result.py output/output.bin output/golden.bin
   ```

### Test TilingKey=3 (BigShape)

1. Edit `glu_kernel_ut.asc` line ~330:
   ```cpp
   tilingData.tilingKey = 3;  // Change to 3
   tilingData.realCoreNum = 4; // Use multiple cores
   ```

2. Rebuild and run:
   ```bash
   cd build && make -j && ./glu_kernel_ut && cd ..
   python3 scripts/verify_result.py output/output.bin output/golden.bin
   ```

### Test Different Shapes

1. Edit `glu_kernel_ut.asc` line ~315:
   ```cpp
   const int64_t batch = 16;
   const int64_t hidden_size = 1024;
   ```

2. Edit `scripts/gen_data.py` line ~50:
   ```python
   batch = 16
   hidden_size = 1024
   ```

3. Regenerate data and rebuild:
   ```bash
   python3 scripts/gen_data.py
   cd build && make -j && ./glu_kernel_ut && cd ..
   python3 scripts/verify_result.py output/output.bin output/golden.bin
   ```

## Troubleshooting

### Build Issues

**Issue**: CMake cannot find CANN
```bash
# Solution: Set environment
source $ASCEND_HOME_PATH/set_env.sh
```

**Issue**: Compiler errors
```bash
# Solution: Check CANN version
cat $ASCEND_HOME_PATH/version.info

# Clean and rebuild
rm -rf build
mkdir build && cd build && cmake .. && make -j
```

### Runtime Issues

**Issue**: Kernel execution hangs
```bash
# Solution: Check NPU status
npu-smi info

# Reset NPU if needed
npu-smi -r
```

**Issue**: Verification fails
```bash
# Solution: Check error statistics
python3 scripts/verify_result.py output/output.bin output/golden.bin

# If errors are small but fail threshold, adjust tolerance
# Edit verify_result.py line ~60
```

### Data Issues

**Issue**: Input/output files missing
```bash
# Solution: Regenerate data
python3 scripts/gen_data.py

# Verify files
ls -lh input/ output/
```

## Performance Benchmarking

To measure kernel performance:

1. Add timing in `glu_kernel_ut.asc`:
   ```cpp
   auto start = std::chrono::high_resolution_clock::now();
   glu<<<blockDim, nullptr, stream>>>(...);
   aclrtSynchronizeStream(stream);
   auto end = std::chrono::high_resolution_clock::now();
   auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
   std::cout << "Kernel execution time: " << duration.count() << " us" << std::endl;
   ```

2. Run multiple iterations for average timing

## Next Steps

1. **Validate all TilingKeys**: Test TilingKey 1, 2, and 3
2. **Test edge cases**: Very small/large shapes, non-aligned sizes
3. **Performance analysis**: Compare execution times across TilingKeys
4. **Integration**: Integrate with full operator test suite

## Summary

This Kernel UT provides:
- ✅ Direct kernel invocation without aclnn overhead
- ✅ All 3 TilingKey implementations
- ✅ CPU golden reference for validation
- ✅ Automated test execution
- ✅ Detailed error analysis
- ✅ Easy customization for different test scenarios

The test is ready for execution on Ascend910B NPU (dav-2201).
