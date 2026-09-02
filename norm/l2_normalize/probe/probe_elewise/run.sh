#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.



# ============================================================================
# l2_normalize ELEWISE 穿刺运行脚本
# 编译(-j16 上限) -> 生成数据 -> cannsim 仿真运行 -> FP64 golden 比对
#
# 运行环境说明：实机 Ascend950PR_9579 当前 NPU Alarm（8C4BA00C），真实 NPU 运行不可用，
# 采用 cannsim 仿真（camodel 直接执行方式，LD_LIBRARY_PATH 前置注入仿真 driver）。
# CANN 统一使用 /workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0（避免与系统
# 默认 cann-9.1.0 混用导致库版本不一致）。
#
# 用法：
#   bash run.sh                  # 完整流程（编译 + 3 case 仿真验证）
#   bash run.sh --skip-build     # 跳过编译复用产物
#   bash run.sh --case1-only     # 只跑主 case [4096]
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

SKIP_BUILD=0
CASE1_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
        --case1-only) CASE1_ONLY=1 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# CANN 环境：统一锁定 cann-9.2.0（任务指定；不沿用系统默认 cann-9.1.0，防混用）
# ---------------------------------------------------------------------------
CANN="/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0"
[ -d "$CANN" ] || die "CANN 目录不存在: $CANN"
export ASCEND_HOME_PATH="$CANN"
export ASCEND_TOOLKIT_HOME="$CANN"
export ASCEND_OPP_PATH="${CANN}/opp"
export ASCEND_AICPU_PATH="$CANN"
# find_package(ASC) 解析路径（覆盖可能残留的 9.1.0 CMAKE_PREFIX_PATH）
export CMAKE_PREFIX_PATH="${CANN}/x86_64-linux/lib64/cmake:${CANN}/compiler/tikcpp/ascendc_kernel_cmake"
export PATH="${CANN}/bin:${CANN}/tools/ccec_compiler/bin:/usr/local/bin:/usr/bin:/bin:${PATH}"

# camodel 仿真目录（cannsim 直接执行方式：LD_LIBRARY_PATH 前置注入仿真 driver）
CAMODEL="${CANN}/tools/simulator/Ascend950PR_9599/camodel"
[ -d "$CAMODEL" ] || die "camodel 目录不存在: $CAMODEL（cannsim 不可用）"

echo "=== [1/4] 编译（ascend950 / dav-3510，-j16 上限） ==="
if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -f "build/l2n_elewise" ] || die "--skip-build 指定但 build/l2n_elewise 不存在"
    echo "跳过编译（复用已有产物）"
else
    mkdir -p build
    cd build
    cmake .. || die "cmake 配置失败"
    make -j16 || die "make 编译失败"
    cd ..
fi
[ -f "build/l2n_elewise" ] || die "编译产物 build/l2n_elewise 不存在"

# ---------------------------------------------------------------------------
# cannsim 仿真执行函数：在 camodel 环境下直接运行直调可执行文件
# LD_LIBRARY_PATH 以命令内联方式注入（camodel 前置）——不 export，避免仿真库
# 泄漏到后续 python 脚本进程（CANN/camodel/driver 自带 libstdc++ 等与 python
# numpy 扩展冲突，会导致 "No module named 'numpy'"）
# ---------------------------------------------------------------------------
run_sim() {
    mkdir -p log/ub_log log_ca run_log
    set +e
    LD_LIBRARY_PATH="${CAMODEL}:${CANN}/lib64:${CANN}/lib64/plugin/opskernel:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver" \
        ./l2n_elewise 2>&1 | tee sim_run.log
    local ec=${PIPESTATUS[0]}
    set -e
    # exit 134 (SIGABRT) 为 camodel 清理阶段已知问题，输出已落盘则可接受
    if [ "$ec" -ne 0 ] && [ "$ec" -ne 134 ]; then
        die "Kernel 仿真运行失败（exit code ${ec}）"
    fi
    [ -f output/output.bin ] || die "仿真运行后 output/output.bin 不存在（静默失败）"
    echo "仿真运行完成（exit=${ec}），输出已写入 output/output.bin"
}

verify_case() {
    local total="$1" ubFormer="$2" tag="$3"
    echo ""
    echo "=== [case ${tag}] total=${total}, ubFormer=${ubFormer} ==="
    export L2N_TOTAL="${total}" L2N_UB_FORMER="${ubFormer}" L2N_EPS=1e-4
    cd "${SCRIPT_DIR}/build"
    rm -f output/output.bin
    python3 ../scripts/gen_data.py || die "gen_data.py 执行失败 (${tag})"
    run_sim
    python3 ../scripts/verify_result.py output/output.bin input/input_x.bin \
        || die "精度验证失败 (${tag})"
    cd "${SCRIPT_DIR}"
}

echo "=== [2/4] 生成测试数据 + [3/4] cannsim 仿真运行 + [4/4] 精度验证 ==="
# 主 case（穿刺场景）：x.shape=[4096]、axis=[]、fp16；ubFormer=640 覆盖公式 tile
# 强制多 tile 流水（每核 3 完整 tile + 1 尾 tile，双缓冲交错）
verify_case 4096 640 "1/3 main [4096] multi-tile"

if [ "${CASE1_ONLY}" -eq 0 ]; then
    # 边界 case：totalNum 非 64 倍数 -> 尾 block(904) + 尾 tile(264) 非对齐，部分掩码通道
    verify_case 5000 640 "2/3 tail-misaligned [5000]"

    # 公式 case：ubFormer=0 走 UB 公式推导（验证 DESIGN §3.4/§3.10 ubFormer 公式 + UB 预算）
    verify_case 2097152 0 "3/3 formula-tile [2097152]"
fi

echo ""
echo "=== 全部 case 通过 ==="
exit 0
