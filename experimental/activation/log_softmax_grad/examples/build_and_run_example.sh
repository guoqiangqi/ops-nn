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
mv CMakeLists.txt.back CMakeLists.txt
# Create a build directory and navigate into it
BUILD_DIR="build"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

cd "$BUILD_DIR"
# Run cmake and make
cmake ../ -DCMAKE_CXX_COMPILER=g++ -DCMAKE_SKIP_RPATH=TRUE && make
cd -

mv CMakeLists.txt CMakeLists.txt.back
echo ""
echo "Build successful. The executable 'execute_logsoftmax_backward_op' is in the '$BUILD_DIR' directory."
echo ""

export ASCEND_SLOG_PRINT_TO_STDOUT=1 && export ASCEND_GLOBAL_LOG_LEVEL=0

if [ -f "build/bin/acl_execute_logsoftmax_backward" ]; then
    ./build/bin/acl_execute_logsoftmax_backward 2>&1 | tee abc.log
fi
