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

# ---- 1. 设置 ASCEND_HOME_PATH ----
# 优先级: BASE_LIBS_PATH > ASCEND_HOME_PATH > ASCEND_AICPU_PATH
if [ -n "$BASE_LIBS_PATH" ]; then
    export ASCEND_HOME_PATH="$BASE_LIBS_PATH"
elif [ -z "$ASCEND_HOME_PATH" ]; then
    if [ -n "$ASCEND_AICPU_PATH" ]; then
        export ASCEND_HOME_PATH="$ASCEND_AICPU_PATH"
    else
        echo "[ERROR] Please set environment variable:"
        echo "  export ASCEND_HOME_PATH=/path/to/cann"
        echo "  or export ASCEND_AICPU_PATH=/path/to/cann"
        echo "  or export BASE_LIBS_PATH=/path/to/cann"
        exit 1
    fi
fi

# 验证路径是否存在
if [ ! -d "$ASCEND_HOME_PATH" ]; then
    echo "[ERROR] ASCEND_HOME_PATH does not exist: $ASCEND_HOME_PATH"
    exit 1
fi

echo "[INFO] Using ASCEND_HOME_PATH: $ASCEND_HOME_PATH"

# ---- 2. 设置构建目录 ----
script_path=$(realpath "$(dirname "$0")")
BUILD_DIR="${script_path}/build_out"

mkdir -p "$BUILD_DIR"
rm -rf "${BUILD_DIR:?}"/*

# ---- 3. 解析 CMakePresets.json ----
# ★ 修复: 检查 preset_parse.py 是否存在
PRESET_PARSE_PY="${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake/fwk_modules/util/preset_parse.py"
if [ ! -f "$PRESET_PARSE_PY" ]; then
    echo "[ERROR] preset_parse.py not found at: $PRESET_PARSE_PY"
    echo "Please check your CANN environment installation."
    exit 1
fi

CMAKEPRESETS_FILE="${script_path}/CMakePresets.json"
if [ ! -f "$CMAKEPRESETS_FILE" ]; then
    echo "[ERROR] CMakePresets.json not found at: $CMAKEPRESETS_FILE"
    exit 1
fi

# ★ 修复: 执行 preset_parse.py 并检查退出码
# 注意: opts 需要保留词分割，因此不加引号（shellcheck disable=SC2046）
opts=$(python3 "$PRESET_PARSE_PY" "$CMAKEPRESETS_FILE") || {
    echo "[ERROR] preset_parse.py execution failed."
    echo "Please check CMakePresets.json format and CANN environment."
    exit 1
}

# ★ 修复: 检查 opts 是否为空
if [ -z "$opts" ]; then
    echo "[WARN] preset_parse.py returned empty options. Continuing without extra options."
fi

# ---- 4. 运行 CMake ----
cmake_version=$(cmake --version | grep "cmake version" | awk '{print $3}')
if [ -z "$cmake_version" ]; then
    echo "[ERROR] Failed to get CMake version. Please ensure CMake is installed."
    exit 1
fi
echo "[INFO] CMake version: $cmake_version"

# 版本比较: 3.19.0 及以上使用预设，否则使用解析出的选项
if [ "$(printf '%s\n' "$cmake_version" "3.19.0" | sort -V | head -n1)" = "$cmake_version" ] && [ "$cmake_version" != "3.19.0" ]; then
    # cmake_version < 3.19.0
    echo "[INFO] Using legacy CMake mode (version < 3.19.0)"
    # ★ 修复: 确保 opts 正确传递（需要词分割）
    # shellcheck disable=SC2086
    cmake -S . -B "$BUILD_DIR" $opts
else
    echo "[INFO] Using CMake preset mode (version >= 3.19.0)"
    cmake -S . -B "$BUILD_DIR" --preset=default
fi

# ★ 修复: 检查 cmake 配置是否成功
if [ $? -ne 0 ]; then
    echo "[ERROR] CMake configuration failed."
    exit 1
fi

# ---- 5. 编译构建 ----
echo "[INFO] Building targets: binary package"
# ★ 修复: 检查构建是否成功
cmake --build "$BUILD_DIR" --target binary package -j"$(nproc)"
if [ $? -ne 0 ]; then
    echo "[ERROR] CMake build failed."
    exit 1
fi

echo "[SUCCESS] Build completed successfully."
echo "[INFO] Output directory: $BUILD_DIR"
