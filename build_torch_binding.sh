#!/bin/bash
set -e

OP_NAME=""
SOC_VERSION="ascend950"
THREAD_NUM=8
VENDOR_NAME="custom"
CANN_ENV=""
CLEAN=0

usage() {
    cat <<EOF
Usage: bash build_torch_binding.sh --ops=<op_name> [options]

Required:
  --ops=<op_name>       Operator name (same as --ops in build.sh)
                        Script will search for <op_name>/pytorch/ under current directory

Options:
  --soc=<soc_version>   SOC version (default: ascend950)
  --vendor_name=<name>  Vendor name for OPP package path (default: custom)
  --cann_env=<path>     Path to CANN set_env.sh to source before build
  --clean               Clean pytorch build directory before building
  -j<N>                 Thread count for make (default: 8)
  -h, --help            Show this help

Prerequisites:
  1. OPP package must be built and installed first (bash build.sh --pkg)
  2. CANN environment must be sourced (set_env.sh), or use --cann_env

Examples:
  bash build_torch_binding.sh --ops=group_norm_silu_quant
  bash build_torch_binding.sh --ops=top_k_top_p_sample_v2 --cann_env=/usr1/env/9.0.0/cann/set_env.sh
  bash build_torch_binding.sh --ops=group_norm_silu_quant --clean
EOF
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --ops=*)
            OP_NAME="${1#*=}"
            ;;
        --soc=*)
            SOC_VERSION="${1#*=}"
            ;;
        --vendor_name=*)
            VENDOR_NAME="${1#*=}"
            ;;
        --cann_env=*)
            CANN_ENV="${1#*=}"
            ;;
        --clean)
            CLEAN=1
            ;;
        -j*)
            THREAD_NUM="${1#-j}"
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
    shift
done

if [[ -z "${OP_NAME}" ]]; then
    echo "Error: --ops=<op_name> is required"
    usage
    exit 1
fi

SEARCH_ROOT="$(pwd)"
FOUND_DIR=$(find "${SEARCH_ROOT}" -maxdepth 3 -type d \( -path "*/build" -o -path "*/build_out" \) -prune -o -type d -name "${OP_NAME}" -print | head -1)
if [[ -z "${FOUND_DIR}" ]]; then
    echo "Error: Cannot find directory '${OP_NAME}' under ${SEARCH_ROOT}"
    exit 1
fi
OP_DIR="$(cd "${FOUND_DIR}" && pwd)"

PYTORCH_DIR="${OP_DIR}/pytorch"
if [[ ! -d "${PYTORCH_DIR}" ]]; then
    echo "Error: Found '${OP_NAME}' at ${OP_DIR}, but no pytorch/ subdirectory exists"
    exit 1
fi

echo "============================================"
echo "  Build PyTorch Binding"
echo "  Operator:  ${OP_NAME}"
echo "  Directory: ${OP_DIR}"
echo "  SOC:       ${SOC_VERSION}"
echo "  Vendor:    ${VENDOR_NAME}"
echo "============================================"

if [[ -n "${CANN_ENV}" ]]; then
    if [[ -f "${CANN_ENV}" ]]; then
        echo "Sourcing CANN environment: ${CANN_ENV}"
        source "${CANN_ENV}"
    else
        echo "Error: CANN env file not found: ${CANN_ENV}"
        exit 1
    fi
fi

if [[ -z "${ASCEND_HOME_PATH}" ]] && [[ -z "${ASC_HOME}" ]]; then
    echo "Error: CANN environment not sourced. ASCEND_HOME_PATH/ASC_HOME not set."
    echo "Run 'source <cann_path>/set_env.sh' first, or use --cann_env=<path>"
    exit 1
fi

PROJECT_ROOT="${OP_DIR}"
while [[ "${PROJECT_ROOT}" != "/" ]]; do
    if [[ -d "${PROJECT_ROOT}/build_out" ]]; then
        break
    fi
    PROJECT_ROOT="$(cd "${PROJECT_ROOT}/.." && pwd)"
done
if [[ "${PROJECT_ROOT}" == "/" ]]; then
    echo "Error: Cannot find build_out/ in any parent of ${OP_DIR}"
    echo "Make sure you have run 'bash build.sh --pkg' first."
    exit 1
fi
BUILD_OUT_DIR="${PROJECT_ROOT}/build_out"
VENDOR_DIR="${BUILD_OUT_DIR}/install/packages/vendors/${VENDOR_NAME}_nn"
OP_API_LIB_DIR="${VENDOR_DIR}/op_api/lib"

if [[ ! -d "${OP_API_LIB_DIR}" ]]; then
    echo ""
    echo "Warning: ${OP_API_LIB_DIR} does not exist."
    echo "Run 'bash build.sh --pkg --ops=${OP_NAME} --soc=${SOC_VERSION}' first."
    echo ""
fi

export ASCEND_CUSTOM_OPP_PATH="${BUILD_OUT_DIR}/install/packages/vendors"
if [[ -d "${OP_API_LIB_DIR}" ]]; then
    export LD_LIBRARY_PATH="${OP_API_LIB_DIR}:${LD_LIBRARY_PATH}"
fi

PYTORCH_BUILD_DIR="${PYTORCH_DIR}/build"
if [[ ${CLEAN} -eq 1 ]] && [[ -d "${PYTORCH_BUILD_DIR}" ]]; then
    echo "Cleaning build directory: ${PYTORCH_BUILD_DIR}"
    rm -rf "${PYTORCH_BUILD_DIR}"
fi

mkdir -p "${PYTORCH_BUILD_DIR}"
cd "${PYTORCH_BUILD_DIR}"

echo ""
echo "=== Running cmake ... ==="
cmake .. -DBUILD_PYTORCH_BINDING=ON

echo ""
echo "=== Running make -j${THREAD_NUM} ... ==="
make -j"${THREAD_NUM}"

SO_FILE=$(ls "${PYTORCH_BUILD_DIR}"/libcustom_ops_*.so 2>/dev/null | head -1)
echo ""
if [[ -n "${SO_FILE}" ]]; then
    echo "============================================"
    echo "  Build SUCCESS"
    echo "============================================"
    echo "  .so file: ${SO_FILE}"
    echo ""
    echo "  To load in Python:"
    echo "    import torch"
    echo "    torch.ops.load_library('${SO_FILE}')"
    echo ""
    echo "  To run precision test:"
    echo "    cd ${OP_DIR}/tests && python3 run_${OP_NAME}_precision_report.py"
else
    echo "============================================"
    echo "  Build FAILED"
    echo "============================================"
    echo "  No .so file found in ${PYTORCH_BUILD_DIR}"
    exit 1
fi
