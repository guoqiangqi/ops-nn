#!/bin/bash
# HardShrink 算子构建脚本

set -e

SUPPORT_COMPUTE_UNITS=("ascend910b")

export BASE_PATH=$(
  cd "$(dirname $0)"
  pwd
)
export BUILD_PATH="${BASE_PATH}/build"
export BUILD_OUT_PATH="${BASE_PATH}/build_out"

CORE_NUMS=$(cat /proc/cpuinfo | grep "processor" | wc -l)
if [ ${CORE_NUMS} -gt 8 ]; then
  CORE_NUMS=8
fi

usage() {
  echo "Build script for hard_shrink operator"
  echo "Usage: bash build.sh [OPTIONS]"
  echo ""
  echo "Options:"
  echo "  -h, --help              Print this help message"
  echo "  --list-socs             List supported SoC versions"
  echo "  -j[n]                   Compile thread nums, default is ${CORE_NUMS}, eg: -j8"
  echo "  --soc=soc_version       Compile for specified Ascend SoC (ascend910b)"
  echo "  --make_clean            Clean build artifacts"
  echo "  -u, --ut                Run UT (Unit Tests)"
  echo "  -s, --st                Run ST (System Tests)"
  echo "  -e, --example           Run examples (requires NPU)"
  echo "  -a, --all               Run all tests (UT + ST)"
  echo ""
  echo "Examples:"
  echo "  bash build.sh --soc=ascend910b -j8"
  echo "  bash build.sh --make_clean"
  echo "  bash build.sh -u                # Run UT tests"
  echo "  bash build.sh -s                # Run ST tests (Real mode, requires NPU)"
  echo "  bash build.sh -a                # Run all tests (UT + ST)"
}

check_compute_unit() {
  local unit="$1"
  for support_unit in "${SUPPORT_COMPUTE_UNITS[@]}"; do
    if [[ "$unit" == "$support_unit" ]]; then
      return 0
    fi
  done
  return 1
}

clean_build() {
  if [ -d "${BUILD_PATH}" ]; then
    echo "Cleaning build directory..."
    rm -rf ${BUILD_PATH}/*
  fi
}

clean_build_out() {
  if [ -d "${BUILD_OUT_PATH}" ]; then
    echo "Cleaning build_out directory..."
    rm -rf ${BUILD_OUT_PATH}/*
  fi
}

# Default values
THREAD_NUM=${CORE_NUMS}
COMPUTE_UNIT=""
ENABLE_CLEAN=FALSE
RUN_UT=FALSE
RUN_ST=FALSE
RUN_EXAMPLE=FALSE

# Parse arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --list-socs)
      echo "Supported SoC versions:"
      for soc in "${SUPPORT_COMPUTE_UNITS[@]}"; do
        echo "  - ${soc}"
      done
      exit 0
      ;;
    -j*)
      THREAD_NUM="${1:2}"
      if [ -z "$THREAD_NUM" ]; then
        THREAD_NUM=${CORE_NUMS}
      fi
      shift
      ;;
    -u|--ut)
      RUN_UT=true
      shift
      ;;
    -s|--st)
      RUN_ST=true
      shift
      ;;
    -a|--all)
      RUN_UT=true
      RUN_ST=true
      shift
      ;;
    -e|--example)
      RUN_EXAMPLE=true
      shift
      ;;
    --make_clean)
      ENABLE_CLEAN=TRUE
      shift
      ;;
    --soc=*)
      COMPUTE_UNIT="${1#*=}"
      shift
      ;;
    -*)
      echo "[ERROR] Invalid option: $1"
      usage
      exit 1
      ;;
    *)
      echo "[ERROR] Unexpected argument: $1"
      usage
      exit 1
      ;;
  esac
done

# Handle clean
if [ "$ENABLE_CLEAN" = "TRUE" ]; then
  clean_build
  clean_build_out
  exit 0
fi

# Check required parameters
if [ -z "$COMPUTE_UNIT" ]; then
  echo "[ERROR] --soc parameter is required"
  usage
  exit 1
fi

# Validate compute unit
if [ -n "$COMPUTE_UNIT" ]; then
  COMPUTE_UNIT=$(echo "$COMPUTE_UNIT" | tr '[:upper:]' '[:lower:]')
  if ! check_compute_unit "$COMPUTE_UNIT"; then
    echo "[ERROR] Invalid SoC version: $COMPUTE_UNIT"
    echo "[INFO] Supported SoC versions: ${SUPPORT_COMPUTE_UNITS[@]}"
    exit 1
  fi
  echo "[INFO] Compile for SoC: ${COMPUTE_UNIT}"
fi

# Prepare cmake arguments
CMAKE_ARGS=""
if [ -n "$COMPUTE_UNIT" ]; then
  CMAKE_ARGS="$CMAKE_ARGS -DASCEND_COMPUTE_UNIT=$COMPUTE_UNIT"
fi

# Create build directory
if [ ! -d "${BUILD_PATH}" ]; then
  mkdir -p "${BUILD_PATH}"
fi

# Clean CMakeCache
[ -f "${BUILD_PATH}/CMakeCache.txt" ] && rm -f ${BUILD_PATH}/CMakeCache.txt

# Configure
echo "----------------------------------------------------------------"
echo "[INFO] Configuring project..."
echo "[INFO] CMAKE_ARGS: ${CMAKE_ARGS}"
cd "${BUILD_PATH}" && cmake ${CMAKE_ARGS} ..

# Build (host + kernel binary + package)
echo "----------------------------------------------------------------"
echo "[INFO] Building project with ${THREAD_NUM} threads..."
cmake --build . --target all binary -- -j ${THREAD_NUM}

# ---------------------------------------------------------------
# WORKAROUND: Create kernel config alias for runtime kernel lookup
# ---------------------------------------------------------------
# The runtime's ParseDynamicKernelConfig searches for "{opInterface}.json"
# where opInterface = kernel function name = "hard_shrink".
# But the build system generates "{opFile}.json" = "hard_shrink_arch32.json".
# When a built-in HardShrink exists in ops_legacy, the runtime falls back to
# the built-in binary (which doesn't support funcEntry), causing 361001.
#
# Fix: Copy hard_shrink_arch32.json → hard_shrink.json so the runtime finds
# the custom vendor's kernel config before falling back to built-in.
# ---------------------------------------------------------------
CONFIG_DIR="${BUILD_PATH}/op_kernel/ascendc_kernels/binary/config/${COMPUTE_UNIT}"
if [ -f "${CONFIG_DIR}/hard_shrink_arch32.json" ] && [ ! -f "${CONFIG_DIR}/hard_shrink.json" ]; then
    echo "[INFO] Creating kernel config alias: hard_shrink.json -> hard_shrink_arch32.json"
    cp "${CONFIG_DIR}/hard_shrink_arch32.json" "${CONFIG_DIR}/hard_shrink.json"
fi

# Now package (so the alias gets included)
cmake --build . --target package -- -j ${THREAD_NUM}

# Check kernel binary
KERNEL_O=$(find ${BUILD_PATH}/op_kernel/ascendc_kernels/binary/${COMPUTE_UNIT} -name "*.o" 2>/dev/null | head -1)
if [ -z "$KERNEL_O" ]; then
    echo "[ERROR] Kernel binary not found"
    exit 1
fi

# Check package
PKG_PATH="${BUILD_PATH}/custom_opp_ubuntu_aarch64.run"
if [ ! -f "$PKG_PATH" ] || [ ! -s "$PKG_PATH" ]; then
    echo "[ERROR] Package not found or empty"
    exit 1
fi

echo "----------------------------------------------------------------"
echo "[INFO] Build completed successfully!"
echo "[INFO] Kernel binary: ${KERNEL_O}"
echo "[INFO] Package: ${PKG_PATH}"

# Run UT tests
if [ "$RUN_UT" = true ]; then
  echo "----------------------------------------------------------------"
  echo "[INFO] Running UT tests..."
  cd "${BASE_PATH}/tests/ut"
  ./run.sh
  UT_RESULT=$?
  cd - > /dev/null
  if [ $UT_RESULT -ne 0 ]; then
    echo "[ERROR] UT tests failed"
    exit 1
  fi
  echo "[INFO] UT tests completed successfully!"
fi

# Run ST tests
if [ "$RUN_ST" = true ]; then
  echo "----------------------------------------------------------------"
  echo "[INFO] Installing operator package for ST tests..."
  if [ ! -f "$PKG_PATH" ]; then
    echo "[ERROR] Package not found: ${PKG_PATH}"
    exit 1
  fi
  ${PKG_PATH}
  if [ $? -ne 0 ]; then
    echo "[ERROR] Failed to install operator package"
    exit 1
  fi
  echo "[INFO] Operator package installed successfully!"

  echo "----------------------------------------------------------------"
  echo "[INFO] Running ST tests (Real mode)..."
  cd "${BASE_PATH}/tests/st"
  ./run.sh
  ST_RESULT=$?
  cd - > /dev/null
  if [ $ST_RESULT -ne 0 ]; then
    echo "[ERROR] ST tests failed"
    exit 1
  fi
  echo "[INFO] ST tests completed successfully!"
fi

# Run examples
if [ "$RUN_EXAMPLE" = true ]; then
  echo "----------------------------------------------------------------"
  echo "[INFO] Installing operator package for examples..."
  if [ ! -f "$PKG_PATH" ]; then
    echo "[ERROR] Package not found: ${PKG_PATH}"
    exit 1
  fi
  ${PKG_PATH}
  if [ $? -ne 0 ]; then
    echo "[ERROR] Failed to install operator package"
    exit 1
  fi
  echo "[INFO] Operator package installed successfully!"

  echo "----------------------------------------------------------------"
  echo "[INFO] Running examples..."
  cd "${BASE_PATH}/examples"
  ./run.sh
  EXAMPLE_RESULT=$?
  cd - > /dev/null
  if [ $EXAMPLE_RESULT -ne 0 ]; then
    echo "[ERROR] Example execution failed"
    exit 1
  fi
  echo "[INFO] Example completed successfully!"
fi

if [ "$RUN_UT" = true ] || [ "$RUN_ST" = true ] || [ "$RUN_EXAMPLE" = true ]; then
  echo "----------------------------------------------------------------"
  echo "[INFO] All tests completed successfully!"
fi
