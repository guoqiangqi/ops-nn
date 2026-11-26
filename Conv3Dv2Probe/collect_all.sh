#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License for the specific language governing permissions and limitations under the License.
# ----------------------------------------------------------------------------

# Conv3Dv2Probe 分支矩阵全量采集脚本(执行机): 一键覆盖所有可切换实现分支的压测日志.
#
# 覆盖的分支维度:
#   - case 0-11 全部探针(搬运/计算/整算子/MIX)
#   - case2/3/4 x dtype{int8,fp16,bf16,fp32}  (Mmad 累加/Fixpipe 量化通路四档)
#   - case2 x --fix-dstride{0,1}              (Fixpipe dstStride 两档口径)
#   - case2 x --variant{0,1}                  (unitFlag 翻转协议/实验无同步分支, 挂死保护+短轮)
#   - case2 fp 系 x --gauss                   (高斯输入分布变体)
#   - case9/10/11 x {默认, --gauss} x {--sample 8, 全量}  (ST 复现主力, ST_FULL=1 切全量)
#
# 用法(在 Conv3Dv2Probe 工程目录下, 已 source CANN 环境):
#   bash collect_all.sh                        # 全矩阵压测(默认 device 0)
#   bash collect_all.sh 1                      # 指定 device
#   bash collect_all.sh 0 -q                   # 快速模式: 基础 case 各 10 轮(无分支矩阵/无 ST 加压)
#   ONLY="case9|case10" bash collect_all.sh    # 只跑名字匹配的条目(正则, 调试/补跑用)
#   SKIP_NOFLIP=1 bash collect_all.sh          # 跳过实验性 no-flip 分支(默认包含)
#   ST_FULL=1 bash collect_all.sh              # ST case 全量比对档(默认 --sample 8; 更慢更严)
#   ST_MULT=5 bash collect_all.sh              # ST 轮数 x5(默认 100 对齐 ST RunTurn)
#   ROUND_MULTIPLIER=10 bash collect_all.sh    # 中间层 case 轮数 x10(默认压测口径 100)
#   RUN_TIMEOUT=1800 ST_TIMEOUT=14400 bash collect_all.sh   # 单次运行超时(默认 600s / 7200s)
#
# 产物: probe_collect_<时间戳>.tar.gz, 内含:
#   consoles/<分支名>.log    每次运行独立全量打屏(含逐轮健康矩阵/FINAL)
#   err/<分支名>/err.log     该次运行的漂移逐元素明细(有漂移时)
#   summary.txt              每次运行一行: 分支名 | 退出码 | FINAL 判定 | 耗时 | 参数
#   env.txt                  环境指纹(CANN/驱动/npu-smi)
# 挂死保护: 每次运行独立 timeout(RUN_TIMEOUT/ST_TIMEOUT), 单分支挂死不阻塞全矩阵.
# no-flip 分支说明: variant=1 是实验分支(无 M->FIX 同步, 可能 hang/错值), 其 UNSTABLE 属预期
#   现象而非电路证据, summary 中已标注 [experimental].
# 内存注意: case11(fp32) device ~2.5GB + host 基线 1.6GB(全量档 host 还需 current 1.6GB),
#   执行机 host 内存不足时先用 --sample 8 快速档(默认)或 ONLY 跳过 case11.

set -u

DEV=${1:-0}
QUICK=0
if [ "${2:-}" = "-q" ]; then
    QUICK=1
fi
MULT=${ROUND_MULTIPLIER:-10}
R_FULL=$((10 * MULT))          # 中间层 case 压测轮数(默认 100)
R_NOFLIP=5                     # 实验分支短轮(挂死/错值风险, 只探行为不压时长)
REPEAT=$((100 * MULT))         # kernel 内重复
ST_MULT=${ST_MULT:-1}
R_ST=$((100 * ST_MULT))        # ST 复现轮数(-r 100 对齐 ST 压测 RunTurn=100)
ST_SAMPLE=8
if [ "${ST_FULL:-0}" = "1" ]; then
    ST_SAMPLE=0
fi
GAUSS_MID=${GAUSS_MID:-1}      # 中间层 fp dtype 的 gauss 变体开关
GAUSS_ST=${GAUSS_ST:-1}        # ST case 的 gauss 变体开关
SKIP_NOFLIP=${SKIP_NOFLIP:-0}
ONLY=${ONLY:-}
TMO=${RUN_TIMEOUT:-600}
TMO_ST=${ST_TIMEOUT:-7200}
SAMPLE_ARG="--sample ${ST_SAMPLE}"
if [ "${ST_SAMPLE}" = "0" ]; then
    SAMPLE_ARG=""              # 全量档: 不传 --sample(默认即全量)
fi

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
TS=$(date +%Y%m%d_%H%M%S)
OUT="${SCRIPT_DIR}/collect_${TS}"
mkdir -p "${OUT}/consoles" "${OUT}/err"

APP_BUILD=${SCRIPT_DIR}/build/conv3dprobe
[ -x "${APP_BUILD}" ] || { echo "[collect][ERROR] ${APP_BUILD} not found, 先完成编译或传包"; exit 1; }
[ -n "${ASCEND_HOME_PATH:-}" ] || { echo "[collect][ERROR] ASCEND_HOME_PATH empty, 先 source set_env.sh"; exit 1; }

# ------------------------- 环境指纹(先采集, 万一后面挂了也有底) -------------------------
{
    echo "=== date ===";             date '+%F %T'
    echo "=== device ${DEV} ==="
    echo "--- npu-smi info ---";     npu-smi info 2>&1 | head -40
    echo "--- fault-event ---";     npu-smi info -t current-fault-event -i "${DEV}" 2>&1 | head -20
    echo "--- CANN ---";            ls -l --time-style=+%F_%T "${ASCEND_HOME_PATH}/version.info" 2>/dev/null
                                    cat "${ASCEND_HOME_PATH}/version.info" 2>/dev/null | head -5
    echo "--- uname ---";           uname -a
    echo "--- matrix knobs ---";    echo "MULT=${MULT} ST_MULT=${ST_MULT} ST_FULL=${ST_FULL:-0} GAUSS_MID=${GAUSS_MID} GAUSS_ST=${GAUSS_ST} SKIP_NOFLIP=${SKIP_NOFLIP} TMO=${TMO} TMO_ST=${TMO_ST}"
} > "${OUT}/env.txt" 2>&1

echo "[collect] output dir: ${OUT}"

# ------------------------- 逐分支执行(独立超时 + 打屏 + 落盘) -------------------------
# name 唯一即日志唯一; err.log 每次运行清空重建, 运行后立即转移归档.
run_case()
{
    local name="$1"; local tmo="$2"; shift 2
    local log="${OUT}/consoles/${name}.log"
    if [ -n "${ONLY}" ] && ! echo "${name}" | grep -qE "${ONLY}"; then
        return 0
    fi
    echo ""
    echo "================ [collect] ${name} (timeout ${tmo}s) : $* ================"
    local t0=${SECONDS}
    timeout -k 60 "${tmo}" "${APP_BUILD}" -d "${DEV}" "$@" 2>&1 | tee "${log}"
    local rc=${PIPESTATUS[0]}
    local dur=$((SECONDS - t0))
    local verdict
    verdict=$(grep -m1 "FINAL:" "${log}" 2>/dev/null || echo "no-final")
    echo "[collect] ${name} exit=${rc} dur=${dur}s ${verdict}"
    if [ -f "${SCRIPT_DIR}/err.log" ]; then
        mkdir -p "${OUT}/err/${name}"
        cp "${SCRIPT_DIR}/err.log" "${OUT}/err/${name}/err.log"
    fi
    {
        echo "${name} | exit=${rc} | dur=${dur}s | ${verdict} | args: $*"
        if [ "${rc}" != "0" ] && echo "${name}" | grep -q "noflip"; then
            echo "  [experimental] no-flip 分支 UNSTABLE/hang 属预期现象, 非电路证据"
        fi
    } >> "${OUT}/summary.txt"
    if [ "${rc}" = "124" ] || [ "${rc}" = "137" ]; then
        echo "[collect] ${name} TIMEOUT/HANGKILL (rc=${rc}), 已跳到下一分支"
    fi
    return 0
}

# ------------------------- 分支矩阵 -------------------------
# A. 基础搬运/计算回归(case0-8 原口径, int8)
run_case "case0_dma"         "${TMO}" -c 0 -r "${R_FULL}" --repeat "${REPEAT}"
run_case "case1_dequant"     "${TMO}" -c 1 -r "${R_FULL}" --repeat "${REPEAT}"
run_case "case5_strided"     "${TMO}" -c 5 -r "${R_FULL}" --repeat "${REPEAT}"
run_case "case6_ncdhw"       "${TMO}" -c 6 -r "${R_FULL}" --repeat "${REPEAT}"
run_case "case7_direct"      "${TMO}" -c 7 -r "${R_FULL}" --repeat "${REPEAT}"
run_case "case8_mini"        "${TMO}" -c 8 -r "${R_FULL}" --repeat "${REPEAT}"

if [ "${QUICK}" -eq 1 ]; then
    run_case "case2_mmad_int8"  "${TMO}" -c 2 -r "${R_FULL}" --repeat "${REPEAT}"
    run_case "case9_st_fp16"    "${TMO_ST}" -c 9  -r "${R_ST}" ${SAMPLE_ARG}
    run_case "case10_st_bf16"   "${TMO_ST}" -c 10 -r "${R_ST}" ${SAMPLE_ARG}
    run_case "case11_st_fp32"   "${TMO_ST}" -c 11 -r "${R_ST}" ${SAMPLE_ARG}
else
    # B. case2/3/4 x dtype 四档(Mmad 累加 + Fixpipe 量化通路分支)
    for dt in int8 fp16 bf16 fp32; do
        run_case "case2_mmad_${dt}"       "${TMO}" -c 2 -r "${R_FULL}" --repeat "${REPEAT}" --dtype "${dt}"
        run_case "case2_${dt}_dstride1"   "${TMO}" -c 2 -r "${R_FULL}" --repeat "${REPEAT}" --dtype "${dt}" --fix-dstride 1
        run_case "case3_load_${dt}"       "${TMO}" -c 3 -r "${R_FULL}" --repeat "${REPEAT}" --dtype "${dt}"
        run_case "case4_nd2nz_${dt}"      "${TMO}" -c 4 -r "${R_FULL}" --repeat "${REPEAT}" --dtype "${dt}"
        # 实验分支: unitFlag 无同步(variant=1, 挂死保护 + 短轮; int8 与 fp 系同机制, 各跑一档代表)
        if [ "${SKIP_NOFLIP}" -eq 0 ]; then
            run_case "case2_${dt}_noflip" "${TMO}" -c 2 -r "${R_NOFLIP}" --repeat 1 --variant 1 --dtype "${dt}"
        fi
    done
    # C. gauss 输入分布变体(仅 fp dtype; int8 输入忽略 gauss)
    if [ "${GAUSS_MID}" -eq 1 ]; then
        for dt in fp16 bf16 fp32; do
            run_case "case2_${dt}_gauss"  "${TMO}" -c 2 -r "${R_FULL}" --repeat "${REPEAT}" --dtype "${dt}" --gauss
        done
    fi
    # D. ST 形态复现主力(case9-11: 默认/高斯 x sample/全量)
    run_case "case9_st_fp16"      "${TMO_ST}" -c 9  -r "${R_ST}" ${SAMPLE_ARG}
    run_case "case10_st_bf16"     "${TMO_ST}" -c 10 -r "${R_ST}" ${SAMPLE_ARG}
    run_case "case11_st_fp32"     "${TMO_ST}" -c 11 -r "${R_ST}" ${SAMPLE_ARG}
    if [ "${GAUSS_ST}" -eq 1 ]; then
        run_case "case9_st_fp16_gauss"  "${TMO_ST}" -c 9  -r "${R_ST}" ${SAMPLE_ARG} --gauss
        run_case "case10_st_bf16_gauss" "${TMO_ST}" -c 10 -r "${R_ST}" ${SAMPLE_ARG} --gauss
        run_case "case11_st_fp32_gauss" "${TMO_ST}" -c 11 -r "${R_ST}" ${SAMPLE_ARG} --gauss
    fi
fi

# ------------------------- 汇总 + 打包 -------------------------
echo "================ [collect] SUMMARY ================"
grep -H "FINAL:" "${OUT}"/consoles/*.log 2>/dev/null
{
    echo "==== branch matrix summary ===="
    cat "${OUT}/summary.txt"
    echo ""
    echo "==== DRIFT cores per branch ===="
    grep -H "baseline=DRIFT" "${OUT}"/consoles/*.log 2>/dev/null | head -80
    echo ""
    echo "==== timeout/hang branches ===="
    grep -E "exit=(124|137)" "${OUT}/summary.txt" || echo "(none)"
} >> "${OUT}/summary.txt"

tar czf "${SCRIPT_DIR}/probe_collect_${TS}.tar.gz" -C "${OUT}" .
echo ""
echo "[collect] ALL DONE. 采集包: ${SCRIPT_DIR}/probe_collect_${TS}.tar.gz ($(du -sh "${SCRIPT_DIR}/probe_collect_${TS}.tar.gz" | cut -f1))"
echo "[collect] 拿走这一个 tar 即可(consoles/err/env/summary 全在内)."
