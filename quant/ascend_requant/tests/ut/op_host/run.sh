#!/bin/bash
# =============================================================================
# ascend_requant_package/tests/ut/op_host/run.sh
# =============================================================================
#
# ROLE: Build and run the AscendRequant unified tiling UT.
#   Unlike the legacy tests/tiling/run.sh (which built its own test_tiling
#   binary via a separate CMake project), this script delegates to the
#   top-level build.sh. The unified tiling UT
#   (target ascend_requant_tiling_ut, source test_ascend_requant_tiling.cpp)
#   is built by the top-level CMakeLists.txt STEP 7 via same-source
#   compilation and tied to the `binary` target so `make binary package`
#   produces it at build/ascend_requant_tiling_ut.
#
#   This ensures a SINGLE build path (no duplicate CMake project for the
#   same source) and matches the ops-nn tests/ut/op_host/ convention.
#
# USAGE:
#   cd ascend_requant/tests/ut/op_host && bash run.sh
#
# PREREQUISITES:
#   - CANN installation with set_env.sh (or ASCEND_HOME_PATH set)
#   - cmake and make available
#   - No device required (host-side only test)
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"   # ascend_requant/ package root

# Source CANN environment setup script if available.
# This sets ASCEND_HOME_PATH, LD_LIBRARY_PATH, and other environment variables.
SET_ENV="${ASCEND_HOME_PATH:-/home/developer/Ascend/cann-9.1.0}/set_env.sh"
if [ -f "${SET_ENV}" ]; then
    . "${SET_ENV}"
fi

# ---------------------------------------------------------------------------
# Step 1: Build the operator package + UT via top-level build.sh.
#   build.sh runs `cmake .. && make -j binary package`. The UT target
#   ascend_requant_tiling_ut is tied to `binary` via add_dependencies, so it
#   is built as a side-effect and placed at build/ascend_requant_tiling_ut.
# ---------------------------------------------------------------------------
"${PKG_DIR}/build.sh"

# ---------------------------------------------------------------------------
# Step 2: Run the unified tiling UT binary.
#   LD_LIBRARY_PATH must include the CANN lib64 dir so the test executable
#   can find CANN shared libraries at runtime (gtest links against pthread
#   only; CANN libs are needed by the included tiling headers).
# ---------------------------------------------------------------------------
export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH}"
"${PKG_DIR}/build/ascend_requant_tiling_ut"
