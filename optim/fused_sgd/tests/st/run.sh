#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# fused_sgd 算子 ST 测试执行脚本（A5 / DAV_3510）

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USE_MOCK=""   # 默认 Real 模式（NPU）
USE_TORCH=""  # PyTorch 接入测试路径

show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --mock          使用 Mock 模式（C++ CPU golden 验证，无需 NPU）"
    echo "  --real          使用 Real 模式（C++ NPU 执行，默认）"
    echo "  --torch         使用 PyTorch 接入测试（torch/ 适配层 + aclnn 两段式，Real/NPU）"
    echo "  --help          显示帮助信息"
    echo ""
    echo "Examples:"
    echo "  $0            # C++ Real 模式（默认，需要 NPU + 已安装 fused_sgd 算子包）"
    echo "  $0 --mock     # C++ Mock 模式（无 NPU 环境，CPU golden 自测 + 框架验证）"
    echo "  $0 --torch    # PyTorch 接入测试（编译 libtorch_adapter.so + L0/L1 全量 NPU 精度对拍）"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --mock) USE_MOCK="-DUSE_MOCK=ON"; shift ;;
        --real) USE_MOCK=""; shift ;;
        --torch) USE_TORCH="1"; shift ;;
        --help|-h) show_help; exit 0 ;;
        *) echo "未知参数: $1"; show_help; exit 1 ;;
    esac
done

# ============================================================================
# PyTorch 接入测试路径（--torch）：编译 torch_adapter.so + 运行 test.py（L0+L1）
# ============================================================================
if [ -n "$USE_TORCH" ]; then
    TORCH_DIR="${SCRIPT_DIR}/torch"
    TORCH_BUILD="${TORCH_DIR}/build"
    echo "========================================"
    echo "fused_sgd PyTorch ST 测试 (A5/DAV_3510)"
    echo "========================================"
    echo "工作目录: ${TORCH_DIR}"

    if ! command -v cmake &> /dev/null; then echo "错误: 未找到 cmake"; exit 1; fi
    if ! python3 -c "import torch" &> /dev/null; then
        echo "错误: 未找到 torch（PyTorch 接入测试需 torch + torch_npu）"; exit 1; fi

    if [ -z "$ASCEND_HOME_PATH" ]; then
        echo "警告: 未设置 ASCEND_HOME_PATH，请先 source CANN set_env.sh"
    fi
    # source 本地算子包 set_env.bash（ASCEND_CUSTOM_OPP_PATH / LD_LIBRARY_PATH）
    PKG_ENV="${SCRIPT_DIR}/custom_opp_install/vendors/custom_nn/bin/set_env.bash"
    if [ -f "${PKG_ENV}" ]; then
        source "${PKG_ENV}"
        echo "已 source 算子包 set_env.bash"
    fi

    LOCAL_OPP="${SCRIPT_DIR}/custom_opp_install/vendors/custom_nn/op_api"
    EXTRA_CMAKE=""
    if [ -f "${LOCAL_OPP}/lib/libcust_opapi.so" ]; then
        EXTRA_CMAKE="-DCUSTOM_OP_INCLUDE_DIR=${LOCAL_OPP}/include -DCUSTOM_OP_LIBRARY=${LOCAL_OPP}/lib/libcust_opapi.so"
        export LD_LIBRARY_PATH=${LOCAL_OPP}/lib:${LD_LIBRARY_PATH}
    fi

    mkdir -p "${TORCH_BUILD}"
    cd "${TORCH_BUILD}"
    echo ""
    echo "CMake 配置..."
    cmake .. -DCMAKE_PREFIX_PATH="$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)')" ${EXTRA_CMAKE}
    echo ""
    echo "编译 libtorch_adapter.so..."
    make -j"$(nproc)"
    echo "编译成功"
    echo ""
    echo "========================================"
    echo "执行 PyTorch L0+L1 测试"
    echo "========================================"
    python3 "${TORCH_DIR}/test.py" --lib "${TORCH_BUILD}/libtorch_adapter.so"
    exit $?
fi

if [ -n "$USE_MOCK" ]; then
    BUILD_DIR="${SCRIPT_DIR}/build-mock"
else
    BUILD_DIR="${SCRIPT_DIR}/build-real"
fi

echo "========================================"
echo "fused_sgd 算子 ST 测试 (C++, A5/DAV_3510)"
echo "========================================"
if [ -n "$USE_MOCK" ]; then
    echo "模式: Mock (CPU golden 验证)"
else
    echo "模式: Real (NPU 执行，默认)"
fi
echo "工作目录: ${SCRIPT_DIR}"
echo "========================================"
echo ""

echo "检查依赖..."
if ! command -v cmake &> /dev/null; then echo "错误: 未找到 cmake"; exit 1; fi
if ! command -v g++ &> /dev/null; then echo "错误: 未找到 g++"; exit 1; fi

if [ -z "$USE_MOCK" ]; then
    if [ -z "$ASCEND_HOME_PATH" ]; then
        echo "警告: 未设置 ASCEND_HOME_PATH 环境变量"
        echo "建议设置: source set_env.sh (in CANN install directory)"
    fi
    # 动态查找已安装的 fused_sgd 定制算子 op_api lib 目录
    CUSTOM_OP_LIB_DIR=""
    for candidate_dir in \
        "${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/lib" \
        "${ASCEND_HOME_PATH}/opp/vendors/fused_sgd_custom/op_api/lib" \
        "/usr/local/Ascend/opp/vendors/customize/op_api/lib"; do
        if [ -d "$candidate_dir" ]; then CUSTOM_OP_LIB_DIR="$candidate_dir"; break; fi
    done
    if [ -n "$CUSTOM_OP_LIB_DIR" ]; then
        export LD_LIBRARY_PATH=${CUSTOM_OP_LIB_DIR}:${LD_LIBRARY_PATH}
        echo "LD_LIBRARY_PATH += ${CUSTOM_OP_LIB_DIR}"
    else
        echo "警告: 未找到 fused_sgd 定制算子 op_api lib 目录（Real 模式需先安装算子包）"
    fi
fi
echo "依赖检查完成"
echo ""

echo "创建构建目录..."
mkdir -p "${BUILD_DIR}"

echo ""
echo "CMake 配置..."
cd "${BUILD_DIR}"
if [ -n "$USE_MOCK" ]; then
    cmake .. -DUSE_MOCK=ON
else
    # 本地已安装的定制算子包（build_out 的 .run 安装到 st/custom_opp_install），
    # 显式喂给 CMake 的 CUSTOM_OP_INCLUDE_DIR / CUSTOM_OP_LIBRARY，避免 find_* 落空。
    LOCAL_OPP="${SCRIPT_DIR}/custom_opp_install/vendors/custom_nn/op_api"
    PKG_ENV="${SCRIPT_DIR}/custom_opp_install/vendors/custom_nn/bin/set_env.bash"
    EXTRA_CMAKE=""
    if [ -f "${LOCAL_OPP}/lib/libcust_opapi.so" ]; then
        EXTRA_CMAKE="-DCUSTOM_OP_INCLUDE_DIR=${LOCAL_OPP}/include -DCUSTOM_OP_LIBRARY=${LOCAL_OPP}/lib/libcust_opapi.so"
        echo "本地定制算子包: ${LOCAL_OPP}"
    fi
    # 关键：ASCEND_CUSTOM_OPP_PATH 使运行期能加载 L0 op_impl/op_proto，
    # 否则 GetWorkspaceSize 内部取 kernel 落空返回 561103（ACLNN_ERR_INNER_NULLPTR）。
    if [ -f "${PKG_ENV}" ]; then
        source "${PKG_ENV}"
        echo "已 source 算子包 set_env.bash（ASCEND_CUSTOM_OPP_PATH / LD_LIBRARY_PATH）"
    fi
    cmake .. ${EXTRA_CMAKE}
fi

echo ""
echo "编译测试程序..."
make -j"$(nproc)"
echo "编译成功"
echo ""

echo "========================================"
echo "执行测试"
echo "========================================"
# 若存在 CSV 展开的 spec 文件，则全量 L0/L1/L2 逐用例 NPU 实跑（fork 隔离）；
# 否则回退到内置硬编码用例集。
SPEC_ARG=""
if [ -z "$USE_MOCK" ] && [ -f "${SCRIPT_DIR}/spec_cases.txt" ]; then
    SPEC_ARG="--spec ${SCRIPT_DIR}/spec_cases.txt"
    echo "spec 驱动: ${SCRIPT_DIR}/spec_cases.txt"
fi
./test_aclnn_fused_sgd ${SPEC_ARG}
TEST_RESULT=$?

echo ""
echo "========================================"
if [ $TEST_RESULT -eq 0 ]; then
    echo "测试结果: PASS ✓"
else
    echo "测试结果: FAIL ✗"
fi
echo "========================================"
echo ""

exit $TEST_RESULT
