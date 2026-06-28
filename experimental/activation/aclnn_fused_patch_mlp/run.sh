#!/bin/bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# 编译并运行 aclnnFusedPatchMlp 算子验证程序
#
# 用法:
#   CPU 仿真: bash run.sh aclnn_fused_patch_mlp ascend910b AiCore cpu
#   NPU 运行: bash run.sh aclnn_fused_patch_mlp ascend910b AiCore npu
#
# 参数说明:
#   <kernel_name>  kernel 函数名, 如 aclnn_fused_patch_mlp
#   <soc_version>  SoC 型号字符串, 如 ascend910b
#   <core_type>    核心类型: AiCore 或 VectorCore
#   <run_mode>     运行模式: cpu | npu

KERNEL_NAME=${1:-aclnn_fused_patch_mlp}
SOC_VERSION=${2:-ascend910b}
CORE_TYPE=${3:-AiCore}
RUN_MODE=${4:-npu}

# ---- 检查 CANN 环境 ----
# 优先级: BASE_LIBS_PATH > ASCEND_HOME_PATH > ASCEND_AICPU_PATH
if [ -n "$BASE_LIBS_PATH" ]; then
    export ASCEND_HOME_PATH="$BASE_LIBS_PATH"
elif [ -z "$ASCEND_HOME_PATH" ]; then
    if [ -n "$ASCEND_AICPU_PATH" ]; then
        export ASCEND_HOME_PATH="$ASCEND_AICPU_PATH"
    else
        echo "[ERROR] ASCEND_HOME_PATH not set. Please source the CANN environment:"
        echo "  source /path/to/cann/set_env.sh"
        exit 1
    fi
fi

# 验证路径是否存在
if [ ! -d "$ASCEND_HOME_PATH" ]; then
    echo "[ERROR] ASCEND_HOME_PATH does not exist: $ASCEND_HOME_PATH"
    exit 1
fi

echo "[INFO] Using ASCEND_HOME_PATH: $ASCEND_HOME_PATH"

SCRIPT_DIR=$(realpath "$(dirname "$0")")
BUILD_OUT="${SCRIPT_DIR}/build_out"
TEST_DIR="${SCRIPT_DIR}/test"

# ---- 统一工作目录: 数据生成和二进制运行都在 TEST_DIR 下 ----
mkdir -p "${TEST_DIR}/input" "${TEST_DIR}/output"
cd "${TEST_DIR}" || exit 1

# ---- 1. 生成测试数据 ----
echo "===== [1/3] Generating test data ====="
python3 "${TEST_DIR}/aclnn_fused_patch_mlp.py"
if [ $? -ne 0 ]; then
    echo "[ERROR] Data generation failed."
    exit 1
fi

# ---- 2. 编译测试程序 ----
echo "===== [2/3] Compiling test (mode=$RUN_MODE) ====="

# tikicpulib 路径 (CANN 9.x 可能在两个位置)
TIKICPU="${ASCEND_HOME_PATH}/tools/tikcpp/tikicpulib"
if [ ! -d "$TIKICPU" ]; then
    TIKICPU="${ASCEND_HOME_PATH}/tools/tikicpulib"
fi

CANN_INC="${ASCEND_HOME_PATH}/include"
CANN_LIB="${ASCEND_HOME_PATH}/lib64"

if [ "$RUN_MODE" = "cpu" ]; then
    # CPU 仿真: 将 kernel.cpp 与 main.cpp 一起编译, 链接 tikicpulib
    TIKU_INC="${TIKICPU}/include"
    TIKU_LIB="${TIKICPU}/lib/${SOC_VERSION}/${CORE_TYPE}"

    # ★ 修复: 直接检查 g++ 退出码
    if ! g++ -std=c++17 -O0 -g \
        -D__CCE_KT_TEST__ \
        -I"${TIKU_INC}" \
        -I"${CANN_INC}" \
        -I"${SCRIPT_DIR}/op_host" \
        -I"${TEST_DIR}" \
        "${SCRIPT_DIR}/op_kernel/${KERNEL_NAME}.cpp" \
        "${TEST_DIR}/main.cpp" \
        -L"${TIKU_LIB}" -ltikicpulib \
        -Wl,-rpath,"${TIKU_LIB}" \
        -o "${TEST_DIR}/test_cpu"; then
        echo "[ERROR] CPU mode compilation failed."
        exit 1
    fi
    BINARY="${TEST_DIR}/test_cpu"

else
    # NPU 模式: 链接 ACL 运行时和算子包库
    if [ ! -f "${BUILD_OUT}/op_host/libcust_opmaster_rt2.0.so" ]; then
        echo "[WARN] Operator not built yet. Running: bash build.sh"
        bash "${SCRIPT_DIR}/build.sh"
        if [ $? -ne 0 ]; then
            echo "[ERROR] Operator build failed. Fix errors first."
            exit 1
        fi
    fi

    # libcust_opapi.so 包含 aclnnaclnnFusedPatchMlp 包装函数,
    # 直接用全路径传入避免 -l 找名字和 libregister 间接依赖问题
    CUST_OPAPI="${BUILD_OUT}/op_host/libcust_opapi.so"
    if [ ! -f "${CUST_OPAPI}" ]; then
        echo "[ERROR] ${CUST_OPAPI} not found."
        echo "        Run: bash build.sh and ensure FATBIN stage completes (needs ascend910b fix)."
        exit 1
    fi

    # ★ 修复: 直接检查 g++ 退出码
    if ! g++ -std=c++17 -O2 \
        -I"${CANN_INC}" \
        -I"${SCRIPT_DIR}/op_host" \
        -I"${BUILD_OUT}/autogen" \
        -I"${TEST_DIR}" \
        "${TEST_DIR}/main.cpp" \
        "${CUST_OPAPI}" \
        -L"${CANN_LIB}" \
        -lascendcl \
        -lnnopbase \
        -Wl,-rpath,"${CANN_LIB}" \
        -Wl,-rpath,"${BUILD_OUT}/op_host" \
        -o "${TEST_DIR}/test_npu"; then
        echo "[ERROR] NPU mode compilation failed."
        exit 1
    fi
    BINARY="${TEST_DIR}/test_npu"

    # 让 ACL 框架能找到自定义算子包
    export LD_LIBRARY_PATH="${BUILD_OUT}/op_host:${CANN_LIB}:${LD_LIBRARY_PATH}"
    export ASCEND_CUSTOM_OPP_PATH="${BUILD_OUT}"
fi

# ---- 3. 运行 ----
echo "===== [3/3] Running test (mode=$RUN_MODE) ====="
"${BINARY}"

echo "===== Done ====="
