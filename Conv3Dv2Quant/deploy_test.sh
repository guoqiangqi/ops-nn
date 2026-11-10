#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details.
# You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
# See the License for the specific language governing permissions and limitations under the License.
# ----------------------------------------------------------------------------

# Conv3Dv2Quant 执行机一站式部署+压测脚本(deploy_test.sh)
#
# 封装"替换算子实现库 -> 环境自检 -> 六用例压测 -> (可选)恢复旧库"全流程, 避免逐条手敲.
# 前提: 已将 conv3dquant_pkg.tar.gz 解包, 当前目录结构:
#   Conv3Dv2Quant/{build/conv3dquant_test, run.sh, loop_run.sh, dvfs_run.sh, deploy_test.sh}
#   libopapi_nn.so(或 libopapi.so, 合并布局) 位于包内(本脚本自动探测).
#
# 用法(在 Conv3Dv2Quant 目录下):
#   bash deploy_test.sh <cann_set_env路径>              # 换库 + 自检 + 六用例压测(默认)
#   bash deploy_test.sh <cann_set_env路径> -c 3         # 只跑指定用例
#   bash deploy_test.sh <cann_set_env路径> --restore    # 仅恢复备份的旧库(测试完回退用)
#   bash deploy_test.sh <cann_set_env路径> --no-replace # 不换库, 只跑压测(库已手动换过时)
#
# 说明:
#   - 换库前自动备份为 <原名>.bak, --restore 可随时回退;
#   - 压测走 PREBUILT=1 通道(跳过编译), 每用例完整打屏在 run_<时间戳>.log;
#   - 任一用例 FAIL 不中断后续用例(全部跑完汇总), 退出码 = FAIL 用例数(0=全 PASS).

set -u

# ------------------------- 参数解析 -------------------------
if [ $# -lt 1 ]; then
    echo "[deploy][ERROR] usage: bash deploy_test.sh <cann_set_env路径> [-c <case_id>] [--restore] [--no-replace]"
    echo "  example: bash deploy_test.sh /usr/local/Ascend/cann/set_env.sh"
    exit 1
fi
SET_ENV="$1"; shift
CASE_SEL=""
DO_replace=1
do_restore=0
while [ $# -ge 1 ]; do
    case "$1" in
        -c|--case)
            [ $# -ge 2 ] || { echo "[deploy][ERROR] option $1 requires a value"; exit 1; }
            CASE_SEL="$2"; shift 2 ;;
        --restore) do_restore=1; shift ;;
        --no-replace) do_replace=0; shift ;;
        *)
            echo "[deploy][ERROR] unknown argument: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

# ------------------------- 恢复模式 -------------------------
if [ "${do_restore}" -eq 1 ]; then
    source "${SET_ENV}" || { echo "[deploy][ERROR] source ${SET_ENV} failed"; exit 1; }
    for lib in libopapi_nn.so libopapi.so; do
        DST="${ASCEND_TOOLKIT_HOME}/lib64/${lib}"
        BAK="${DST}.bak"
        if [ -f "${BAK}" ]; then
            cp -f "${BAK}" "${DST}" && echo "[deploy] restored ${DST} from backup"
        fi
    done
    echo "[deploy] restore done. (note: source set_env.sh again if needed)"
    exit 0
fi

# ------------------------- 换库 -------------------------
# 探测包内携带的新库: 优先 libopapi_nn.so(分立布局), 其次 libopapi.so(合并布局)
NEW_LIB=""
for cand in libopapi_nn.so libopapi.so; do
    for search_dir in "${SCRIPT_DIR}" "${SCRIPT_DIR}/.." "${SCRIPT_DIR}/build"; do
        if [ -f "${search_dir}/${cand}" ]; then
            NEW_LIB="${search_dir}/${cand}"
            NEW_LIB_NAME="${cand}"
            break 2
        fi
    done
done

if [ "${do_replace}" -eq 1 ]; then
    if [ -z "${NEW_LIB}" ]; then
        echo "[deploy][ERROR] no libopapi_nn.so/libopapi.so found next to this script;"
        echo "  put the new lib from the compile env in ${SCRIPT_DIR} (or parent), or rerun with --no-replace."
        exit 1
    fi
    source "${SET_ENV}" || { echo "[deploy][ERROR] source ${SET_ENV} failed"; exit 1; }
    DST="${ASCEND_TOOLKIT_HOME}/lib64/${NEW_LIB_NAME}"
    if [ ! -f "${DST}" ]; then
        echo "[deploy][ERROR] ${DST} not found on this machine; CANN layout mismatch (expect ${NEW_LIB_NAME})."
        exit 1
    fi
    echo "[deploy] replacing ${DST} with ${NEW_LIB} (backup -> ${DST}.bak)"
    ls -l --time-style=+%F_%T "${DST}"
    cp -f "${DST}" "${DST}.bak" || { echo "[deploy][ERROR] backup failed(need sudo?)"; exit 1; }
    cp -f "${NEW_LIB}" "${DST}" || { echo "[deploy][ERROR] replace failed(need sudo?)"; exit 1; }
    ls -l --time-style=+%F_%T "${DST}"
else
    source "${SET_ENV}" || { echo "[deploy][ERROR] source ${SET_ENV} failed"; exit 1; }
    echo "[deploy] --no-replace: skip lib replacement, run tests directly"
fi

# ------------------------- 压测 -------------------------
export PREBUILT=1

if [ -n "${CASE_SEL}" ]; then
    CASES="${CASE_SEL}"
else
    CASES="0 1 2 3 4 5"   # 六用例: 0=int8->fp16/f32bias 1=bf16/f32bias 2=fp16/f16bias 3=stride2 4=dilation/bf16 5=FZ3D+WeightNz
fi

FAIL_CNT=0
FAILED_CASES=""
for c in ${CASES}; do
    echo ""
    echo "================ [deploy] case ${c} ================"
    if ! bash "${SCRIPT_DIR}/run.sh" -d 0 -c "${c}"; then
        FAIL_CNT=$((FAIL_CNT + 1))
        FAILED_CASES="${FAILED_CASES} ${c}"
        echo "[deploy][ALERT] case ${c} FAILED (details in run_*.log / err.log)"
    fi
done

# ------------------------- 汇总 -------------------------
echo ""
echo "================ [deploy] SUMMARY ================"
if [ "${FAIL_CNT}" -eq 0 ]; then
    echo " ALL PASS: cases [${CASES}]"
else
    echo " FAILED (${FAIL_CNT}): cases [${FAILED_CASES} ]"
    echo " - check run_<时间戳>.log for full console output"
    echo " - check err.log for inconsistent elements (NDHWC coords)"
    echo " - 161002 NDHWC error => new lib not loaded; verify replacement & re-source env"
    echo " - restore old lib anytime: bash $0 <set_env路径> --restore"
fi
exit "${FAIL_CNT}"
