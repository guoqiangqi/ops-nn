#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
CLEAN_BUILD=true

while [[ $# -gt 0 ]]; do
    case $1 in
        -c|--clean)
            if [ "$2" = "false" ]; then CLEAN_BUILD=false; shift 2; else CLEAN_BUILD=true; shift; fi ;;
        -h|--help)
            echo "Usage: $0 [--clean false]"; exit 0 ;;
        *) shift ;;
    esac
done

echo "========================================"
echo "soft_shrink_grad UT 测试"
echo "========================================"

if [ -z "$ASCEND_HOME_PATH" ]; then
    export ASCEND_HOME_PATH=/home/developer/Ascend/cann
fi
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH}

if [ "$CLEAN_BUILD" = true ]; then rm -rf "${BUILD_DIR}"; fi
mkdir -p "${BUILD_DIR}"

cd "${BUILD_DIR}" && cmake ..
make -j$(nproc)

echo "========================================"
echo "执行 UT 测试"
echo "========================================"

cd "${BUILD_DIR}/op_host"
./soft_shrink_grad_op_host_ut
TEST_RESULT=$?

echo "========================================"
if [ $TEST_RESULT -eq 0 ]; then echo "测试结果: PASS"; else echo "测试结果: FAIL"; fi
echo "========================================"
exit $TEST_RESULT
