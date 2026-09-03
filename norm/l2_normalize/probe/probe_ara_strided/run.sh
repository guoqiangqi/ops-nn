#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.



# ============================================================================
# l2_normalize ARA_STRIDED 穿刺运行脚本
# 编译(-j16 上限) -> 生成数据 -> cannsim 仿真运行 -> FP64 golden 比对
#
# 运行环境说明：实机 Ascend950PR_9579 当前 NPU Alarm（8C4BA00C），真实 NPU 运行不可用，
# 采用 cannsim 仿真（camodel 直接执行方式，LD_LIBRARY_PATH 前置注入仿真 driver）。
# CANN 统一使用工作区版本 cann-9.2.0（AI_HANDOFF 约定；编译与仿真同树，禁止混用）。
#
# 用法：
#   bash run.sh                  # 完整流程（编译 + 全部 case 仿真验证）
#   bash run.sh --skip-build     # 跳过编译复用产物
#   bash run.sh --case1-only     # 只跑主 case [4,64,128]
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

# CANN 统一使用工作区版本 cann-9.2.0（AI_HANDOFF 约定；编译与仿真同树，禁止混用）。
# 注意：本机全局环境默认 ASCEND_HOME_PATH 指向 /home/developer/Ascend/cann-9.1.0，
# 因此这里不读该变量，只允许 L2N_PROBE_CANN 显式覆盖。
CANN="${L2N_PROBE_CANN:-/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0}"
[ -d "$CANN" ] || die "CANN 目录不存在: $CANN"
# shellcheck disable=SC1091
source "${CANN}/bin/setenv.bash" 2>/dev/null || true
export ASCEND_HOME_PATH="$CANN"
export ASCEND_TOOLKIT_HOME="$CANN"
export ASCEND_OPP_PATH="${CANN}/opp"
export ASCEND_AICPU_PATH="$CANN"

# camodel 仿真目录（cannsim 直接执行方式：LD_LIBRARY_PATH 前置注入仿真 driver）
CAMODEL="${CANN}/tools/simulator/Ascend950PR_9599/camodel"
[ -d "$CAMODEL" ] || die "camodel 目录不存在: $CAMODEL（cannsim 不可用）"

echo "=== [1/4] 编译（ascend950 / dav-3510，-j16 上限） ==="
if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -f "build/l2n_ara" ] || die "--skip-build 指定但 build/l2n_ara 不存在"
    echo "跳过编译（复用已有产物）"
else
    mkdir -p build
    cd build
    cmake .. || die "cmake 配置失败"
    make -j16 || die "make 编译失败"
    cd ..
fi
[ -f "build/l2n_ara" ] || die "编译产物 build/l2n_ara 不存在"

# ---------------------------------------------------------------------------
# cannsim 仿真执行函数：在 camodel 环境下直接运行直调可执行文件
# ---------------------------------------------------------------------------
run_sim() {
    export ASCEND_HOME_PATH="$CANN"
    export ASCEND_TOOLKIT_HOME="$CANN"
    export ASCEND_OPP_PATH="${CANN}/opp"
    export ASCEND_AICPU_PATH="$CANN"
    export LD_LIBRARY_PATH="${CAMODEL}:${CANN}/lib64:${CANN}/lib64/plugin/opskernel:${LD_LIBRARY_PATH:-}"
    mkdir -p log/ub_log log_ca run_log
    set +e
    ./l2n_ara 2>&1 | tee sim_run.log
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
    local a1="$1" r="$2" a0="$3" tag="$4" pattern="${5:-randn}"
    echo ""
    echo "=== [case ${tag}] x=[${a1},${r},${a0}], pattern=${pattern} ==="
    export L2N_A1="${a1}" L2N_R="${r}" L2N_A0="${a0}" L2N_EPS=1e-4 L2N_PATTERN="${pattern}"
    cd "${SCRIPT_DIR}/build"
    rm -f output/output.bin
    python3 ../scripts/gen_data.py || die "gen_data.py 执行失败 (${tag})"
    run_sim
    python3 ../scripts/verify_result.py output/output.bin input/input_x.bin \
        || die "精度验证失败 (${tag})"
    cd "${SCRIPT_DIR}"
}

echo "=== [2/4] 生成测试数据 + [3/4] cannsim 仿真运行 + [4/4] 精度验证 ==="
# 主 case：穿刺场景 x.shape=[4, 64, 128]、axis=[1]（R 非尾轴，A0>1，多 tile 多核）
verify_case 4 64 128 "1/5 main [4,64,128] full-load"

if [ "${CASE1_ONLY}" -eq 0 ]; then
    # 分载形态：R=512 > rChunkMax(255) -> rChunk=255 行分批 + 跨批 Add 合并 + Pass B 重读
    verify_case 2 512 64 "2/5 row-split [2,512,64]"
    # 尾 tile 非对齐：A0=100 -> tiles=[64, 36]，尾 tile 36 列（tileAligned=48 非 2VL）+ 奇数 R=33
    verify_case 3 33 100 "3/5 tail-misaligned [3,33,100]"
    # 公式顺序判别：全 1e-4，平方和 < eps -> eps 下限生效（先 Maxs 后 Sqrt 才能得 0.01）
    verify_case 4 64 128 "4/5 eps-floor [4,64,128]" eps_floor
    # fp16 上溢边界：全 60000.0（60000^2 超 fp16 上限），验证 FP32 升精度平方路径
    verify_case 4 64 128 "5/5 fp16-overflow [4,64,128]" fp16_max
fi

echo ""
echo "=== 全部 case 通过 ==="
exit 0
