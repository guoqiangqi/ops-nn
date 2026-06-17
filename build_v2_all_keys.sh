#!/bin/bash
set -e

echo "=== Building V2 with all tiling keys ==="

# Source CANN environment
source /workspace/r00944405/CANN_AddRmsnormQuantV2/cann/set_env.sh

# Clean old build artifacts
echo "Cleaning old V2 binary artifacts..."
rm -rf build/binary/ascend950/gen/add_rms_norm_quant_v2
rm -rf build/binary/ascend950/bin/ascend950/add_rms_norm_quant_v2
rm -rf build/tbe/config/ascend950/add_rms_norm_quant_v2

# Run cmake to generate build files
echo "Running cmake..."
cd build
cmake -DBUILD_PATH=/workspace/r00944405/add_rms_norm_quant_v2_0613/ops-nn/build \
      -DENABLE_CUSTOM=TRUE \
      -DENABLE_PACKAGE=TRUE \
      -DENABLE_BINARY=TRUE \
      -DASCEND_COMPUTE_UNIT=ascend950 \
      "-DASCEND_OP_NAME=add_rms_norm_quant_v2" \
      .. >/dev/null

# Add tiling_key configuration
echo "Adding tiling_key configuration..."
cd ..
echo "AddRmsNormQuantV2@ascend950@--tiling_key=1000-1172;2000-2172" > build/autogen/custom_opc_options.ini
cat build/autogen/custom_opc_options.ini

# Regenerate binary scripts with tiling keys
echo "Regenerating binary scripts..."
cd build
cmake --build . --target gen_bin_scripts -- -j16 >/dev/null 2>&1

# Verify tiling_key is in build scripts
echo "Verifying tiling_key in build scripts..."
if grep -q "tiling_key" binary/ascend950/gen/add_rms_norm_quant_v2/AddRmsNormQuantV2-add_rms_norm_quant_v2_apt-0.sh; then
    echo "✓ tiling_key parameter found in build scripts"
else
    echo "✗ ERROR: tiling_key parameter NOT found in build scripts"
    exit 1
fi

# Build binary
echo "Building binary with all tiling keys..."
cmake --build . --target prepare_binary_compile_ascend950 -- -j1 >/dev/null 2>&1
cmake --build . --target binary -- -j16 2>&1 | tee /tmp/v2_binary_compile.log | tail -20

# Check if build succeeded
if [ ${PIPESTATUS[0]} -eq 0 ]; then
    echo "✓ Binary build succeeded"
else
    echo "✗ Binary build failed"
    exit 1
fi

# Package
echo "Packaging..."
cd ..
bash build.sh --pkg --soc=ascend950 --ops=add_rms_norm_quant_v2 -j16 2>&1 | tail -20

echo "=== Build complete ==="
