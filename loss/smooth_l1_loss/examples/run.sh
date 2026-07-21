#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# smooth_l1_loss 算子 GE IR 图通路验证脚本

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOC_VERSION="ascend950"
VENDOR_NAME="custom_nn"
CLEAN_BUILD=false

show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "smooth_l1_loss 算子 GE IR 图通路验证"
    echo ""
    echo "Options:"
    echo "  --soc=<soc>      设置 SOC 版本（默认: ascend950）"
    echo "  --vendor=<name>  设置 vendor 名称（默认: custom_nn）"
    echo "  --clean          清理构建目录后退出"
    echo "  -h, --help       显示帮助信息"
    echo ""
    echo "前置条件："
    echo "  - 算子包已编译并安装到 \${ASCEND_HOME_PATH}/opp/vendors/${VENDOR_NAME}/"
    echo "  - NPU 设备可用"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --soc=*)
            SOC_VERSION="${1#*=}"
            shift
            ;;
        --vendor=*)
            VENDOR_NAME="${1#*=}"
            shift
            ;;
        --clean)
            CLEAN_BUILD=true
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            show_help
            exit 1
            ;;
    esac
done

BUILD_DIR="${SCRIPT_DIR}/build-geir"

if [ "$CLEAN_BUILD" = true ]; then
    echo "清理构建目录..."
    rm -rf "${BUILD_DIR}"
    echo "清理完成"
    exit 0
fi

echo "========================================"
echo "smooth_l1_loss 算子 GE IR 图通路验证"
echo "========================================"
echo "SOC: ${SOC_VERSION}"
echo "Vendor: ${VENDOR_NAME}"
echo "工作目录: ${SCRIPT_DIR}"
echo "========================================"
echo ""

echo "检查依赖..."
if ! command -v cmake &> /dev/null; then
    echo "错误: 未找到 cmake"
    exit 1
fi
if ! command -v g++ &> /dev/null; then
    echo "错误: 未找到 g++"
    exit 1
fi
echo "依赖检查完成"
echo ""

echo "设置环境变量..."
if [ -z "$ASCEND_HOME_PATH" ]; then
    if [ -f "/mnt/docker/zjyzj-cannbot/cann/cann-9.1.0/set_env.sh" ]; then
        source /mnt/docker/zjyzj-cannbot/cann/cann-9.1.0/set_env.sh
    else
        echo "警告: 未设置 ASCEND_HOME_PATH 环境变量"
        echo "使用默认路径: /usr/local/Ascend/cann"
        export ASCEND_HOME_PATH=/usr/local/Ascend/cann
    fi
fi

export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64:${ASCEND_HOME_PATH}/x86_64-linux/lib64:${LD_LIBRARY_PATH}

BINARY_CONFIG_PATH="${ASCEND_HOME_PATH}/opp/vendors/${VENDOR_NAME}/op_impl/ai_core/tbe/kernel/config/${SOC_VERSION}"
if [ -d "${BINARY_CONFIG_PATH}" ]; then
    export BINARY_CONFIG_PATH
    echo "BINARY_CONFIG_PATH: ${BINARY_CONFIG_PATH}"
else
    echo "警告: 未找到 binary config 目录 ${BINARY_CONFIG_PATH}"
    echo "GE 将使用默认搜索路径"
fi
echo "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}"
echo "环境变量设置完成"
echo ""

echo "创建构建目录: ${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

echo ""
echo "CMake 配置..."
_ORIG_CMAKE="${SCRIPT_DIR}/CMakeLists.txt"
_BACKUP="${SCRIPT_DIR}/.CMakeLists.bak"
_RESTORE_CMDS=""
if [ -f "${_ORIG_CMAKE}" ]; then
    mv "${_ORIG_CMAKE}" "${_BACKUP}"
    cp "${SCRIPT_DIR}/CMakeLists_geir.txt" "${_ORIG_CMAKE}"
    _RESTORE_CMDS="mv \"${_BACKUP}\" \"${_ORIG_CMAKE}\" 2>/dev/null"
else
    cp "${SCRIPT_DIR}/CMakeLists_geir.txt" "${_ORIG_CMAKE}"
    _RESTORE_CMDS="rm -f \"${_ORIG_CMAKE}\" 2>/dev/null"
fi
trap "eval ${_RESTORE_CMDS}" EXIT
cd "${BUILD_DIR}"
cmake -DCMAKE_CXX_COMPILER=g++ -DCMAKE_SKIP_RPATH=TRUE "${SCRIPT_DIR}"

echo ""
echo "编译 GE IR 调用示例..."
make -j$(nproc)
echo "编译成功"
echo ""

eval ${_RESTORE_CMDS}
trap - EXIT

echo "========================================"
echo "执行 GE IR 图通路验证"
echo "========================================"
echo ""
echo ">>> 运行 test_geir_smooth_l1_loss <<<"
echo ""
cd bin
./test_geir_smooth_l1_loss 0

EXAMPLE_RESULT=$?

echo ""
echo "========================================"
if [ $EXAMPLE_RESULT -eq 0 ]; then
    echo "执行结果: PASS"
else
    echo "执行结果: FAIL"
fi
echo "========================================"
echo ""

exit $EXAMPLE_RESULT
