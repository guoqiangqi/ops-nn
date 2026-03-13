#!/bin/bash
set -e

# This script is for compiling the C++ project only.

# ==============================================================================
# 1. ENVIRONMENT SETUP
# ==============================================================================
# Find Ascend installation path
if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    if [ -d "$HOME/Ascend/ascend-toolkit/latest" ]; then
        _ASCEND_INSTALL_PATH=$HOME/Ascend/ascend-toolkit/latest
    else
        # Default fallback path
        _ASCEND_INSTALL_PATH=/usr/local/Ascend/ascend-toolkit/latest
    fi
fi

# Source the official environment script
echo "INFO: Sourcing environment from $_ASCEND_INSTALL_PATH/bin/setenv.bash"
set +e
source "$_ASCEND_INSTALL_PATH/bin/setenv.bash"
set -e
echo "INFO: Environment setup complete."
echo ""

# ==============================================================================
# 2. BUILD THE PROJECT
# ==============================================================================
echo "INFO: Building the project..."

# Create a build directory and navigate into it
BUILD_DIR="build"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# Run cmake and make (keep RPATH so custom libs resolve at runtime)
cmake ..
make

echo ""
echo "Build successful. The executable 'execute_smooth_l1_loss_op' is in the '$BUILD_DIR' directory."
echo ""
exit 0
