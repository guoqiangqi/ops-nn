#!/bin/bash
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
set -e
CSV=example_case.csv
PY=gendata.py

init_case() {
    rm -rf build
    rm -rf input
    rm -rf output
}

run_case() {
    echo "[ START RUN ......      ]"
    if [ -d build ]; then
    init_case
    fi

    mkdir build
    mkdir input
    mkdir output

    cd build
    # 检查环境变量
    : ${ASCEND_AICPU_PATH:?Environment variable ASCEND_HOME_PATH is not set}
    echo "${ASCEND_AICPU_PATH}"
    # 设置默认 host 架构（可被环境变量覆盖）
    : ${ASCEND_HOST_ARCH:=x86_64-linux}
    echo "${ASCEND_HOST_ARCH}"

    start=$(date +%s.%N)
    cmake \
        -DCMAKE_C_COMPILER=${ASCEND_AICPU_PATH}/${ASCEND_HOST_ARCH}/ccec_compiler/bin/bisheng \
        -DCMAKE_CXX_COMPILER=${ASCEND_AICPU_PATH}/${ASCEND_HOST_ARCH}/ccec_compiler/bin/bisheng \
        ..
    end=$(date +%s.%N)
    cmake_time=$(awk -v start="$start" -v end="$end" 'BEGIN {print end - start}')

    start=$(date +%s.%N)
    make VERBOSE=1
    end=$(date +%s.%N)
    make_time=$(awk -v s="$start" -v e="$end" 'BEGIN{printf "%.2f", e-s}')
    
    cd ..
    TOTAL_LINES=$(($(wc -l < "$CSV") - 1))
    echo "Total cases: $TOTAL_LINES"

    start=$(date +%s.%N)
    for ((i=1; i<=TOTAL_LINES; i++)); do
        echo "=============================="
        echo "Running case line: $i"
        rm -rf input
        rm -rf output
        mkdir input
        mkdir output
        python3 "$PY" "$CSV" "$i"
        ./build/demo_conv3dv2 "$i"
        python3 compare.py "$CSV" "$i"
        echo "Finished case line: $i"
    done
    end=$(date +%s.%N)
    run_time=$(awk -v start="$start" -v end="$end" 'BEGIN {print end - start}')

    echo "=== DEMO TIME SUMMARY ==="
    echo "cmake_time: ${cmake_time}s"
    echo "make_time:  ${make_time}s"
    echo "run_time:   ${run_time}s"

}

run_case

# 脚本的调用命令
# ./run.sh