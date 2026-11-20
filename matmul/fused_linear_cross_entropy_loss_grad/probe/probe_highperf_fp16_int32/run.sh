# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details on how to use this file.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# probe_highperf_fp16_int32 模板穿刺运行脚本
# 编译 → 生成测试数据 → NPU 运行（int32/int64 双跑）→ 精度验证 + TilingKey 收敛证据
#
# 用法：
#   bash run.sh                # 完整流程（case1 + case2 + case3）
#   bash run.sh --skip-build   # 跳过编译
#   bash run.sh --case 1       # 仅 case1
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

SKIP_BUILD=0
CASE_SEL="all"
while [ $# -gt 0 ]; do
    case "$1" in
        --skip-build) SKIP_BUILD=1 ;;
        --case) CASE_SEL="$2"; shift ;;
    esac
    shift
done

die() { echo "ERROR: $*" >&2; exit 1; }

echo "=== [1/3] 设置 CANN 环境 ==="
[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH 未设置，请先 source CANN 环境"
source "${ASCEND_HOME_PATH}/set_env.sh" || die "set_env.sh 执行失败"

if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -f "build/flceg_probe" ] || die "--skip-build 指定但 build/flceg_probe 不存在"
    echo "=== [2/3] 跳过编译（复用已有产物）==="
else
    echo "=== [2/3] 编译（dav-3510）==="
    mkdir -p build
    cd build
    cmake .. || die "cmake 配置失败"
    make -j8 || die "make 编译失败"
    cd ..
fi

run_case() {
    local BT=$1 V=$2 H=$3
    echo "=== [3/3] case: BT=${BT} V=${V} H=${H} ==="
    cd build
    rm -rf output input
    python3 ../scripts/gen_data.py "${BT}" "${V}" "${H}" || die "gen_data.py 执行失败（case BT=${BT}）"
    "./flceg_probe" "${BT}" "${V}" "${H}" || die "Kernel 运行失败（case BT=${BT}，exit code $?）"
    python3 ../scripts/verify_result.py "${BT}" "${V}" "${H}" || die "精度验证失败（case BT=${BT}）"
    cd ..
}

if [ "${CASE_SEL}" = "1" ] || [ "${CASE_SEL}" = "all" ]; then
    run_case 64 256 128   # case1：正常 shape（16 对齐主 case）
fi
if [ "${CASE_SEL}" = "2" ] || [ "${CASE_SEL}" = "all" ]; then
    run_case 16 128 64    # case2：V=128 下界（16 对齐）
fi
if [ "${CASE_SEL}" = "3" ] || [ "${CASE_SEL}" = "all" ]; then
    run_case 13 128 64    # case3：BT 非 8 倍数位图尾块（padding bit 置 1，仅读前 BT bit；spec boundary）
fi

echo "=== 完成 ==="
exit 0
