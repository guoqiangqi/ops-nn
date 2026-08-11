#!/bin/bash
# =============================================================================
# ascend_requant_package/tests/ut/op_api/run.sh
# =============================================================================
#
# ROLE: Build and run the AscendRequant ACLNN integration test.
#   This script performs three steps:
#   1. Build + install the AscendRequant vendor operator package via build.sh
#   2. Build the ACLNN test binary in a local build/ directory via cmake + make
#   3. Run the test with the vendor library in LD_LIBRARY_PATH
#
# USAGE:
#   cd ascend_requant/tests/ut/op_api && bash run.sh
#
# PREREQUISITES:
#   - CANN installation at default path (or set ASCEND_OPP_PATH)
#   - build.sh at ../../build.sh (package root; builds and installs the operator package)
#   - cmake and make available
#
# OPERATOR NAME VARIANTS:
#   PascalCase   : AscendRequant   — vendor package name (used in paths)
#   snake_case   : ascend_requant  — filename
#   UPPER_SNAKE  : ASCEND_REQUANT  — (not used directly)
#
# NAME REPLACEMENT RULES (to create FooBar test):
#   test_aclnn_ascend_requant -> test_aclnn_foo_bar   (executable + project name)
#   AscendRequant -> FooBar                            (vendor paths in LD_LIBRARY_PATH)
#   ascend_requant -> foo_bar                          (comment references)
# =============================================================================

# Build the AscendRequant operator package, build the aclnn test, and run it.
set -e

# Determine script directory; build.sh lives at the package root (../../../).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_SH="${SCRIPT_DIR}/../../../build.sh"

# ---------------------------------------------------------------------------
# Step 1: Build + install the custom operator package.
#   build.sh compiles the operator and installs it into
#   $ASCEND_OPP_PATH/vendors/AscendRequant/. The test links against the
#   installed headers and libraries.
# ---------------------------------------------------------------------------
"${BUILD_SH}"

# ---------------------------------------------------------------------------
# Step 2: Build the aclnn test in this script's own build/ directory.
#   Clean out prior build artifacts, then configure and compile.
# ---------------------------------------------------------------------------
cd "${SCRIPT_DIR}"
rm -rf build
mkdir -p build
cd build
cmake ..
make

# ---------------------------------------------------------------------------
# Step 3: Run the test against the freshly installed operator.
#   LD_LIBRARY_PATH must include the vendor's lib directory so the runtime
#   loader can find cust_opapi.so and related libraries.
#   $ASCEND_OPP_PATH is set by set_env.sh (or similar CANN setup script).
#   To create FooBar: change AscendRequant -> FooBar in the path.
# ---------------------------------------------------------------------------
export LD_LIBRARY_PATH=${ASCEND_OPP_PATH}/vendors/AscendRequant/op_api/lib/:${LD_LIBRARY_PATH}
./test_aclnn_ascend_requant
