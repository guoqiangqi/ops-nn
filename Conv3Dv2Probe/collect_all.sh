#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details.
# You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
# See the License for the specific language governing permissions and limitations under the License.
# ----------------------------------------------------------------------------

# Conv3Dv2Probe 批量采集脚本(执行机): case 0-11 顺序跑, 每个case独立日志目录,
# 结束打包所有证据(consoles + err明细 + 环境 + 健康矩阵汇总), 一个 tar 全带走.
#
# 用法(在 Conv3Dv2Probe 工程目录下, 已 source CANN 环境):
#   bash collect_all.sh [device_id]                 # 默认全流程: 全 case + 单核最小化首验 + ST 快速档
#   bash collect_all.sh [device_id] -q              # 快速模式: 只全核各跑 10 轮(不单核/不加压)
#   ROUND_MULTIPLIER=10 bash collect_all.sh 0        # 加压: 轮数乘 10(ST case 用 --st-mult 加压轮数)
#   ST_FULL=1 bash collect_all.sh 0                 # ST case(case9-11) 用全量比对档(默认 --sample 8 快速档)
#
# 产物: probe_collect_<时间戳>.tar.gz, 内含:
#   consoles/case<N>.log     各 case 全量打屏(含逐轮健康矩阵/最终 FINAL)
#   err/case<N>/err.log      各 case 漂移逐元素明细(有漂移时)
#   summary.txt              各 case 结果一行汇总
#   env.txt                  环境指纹(CANN/驱动/npu-smi/核数)
# 前台逐 case 打屏, 同时全程落盘; 建议在 tmux/nohup 下执行(断连不中断: tmux 或 nohup 包外层).
# 内存注意: case11(fp32) device ~2.5GB + host 基线 1.6GB(全量档 host 还需 current 1.6GB),
#   执行机 host 内存不足时先用 --sample 8 快速档(默认)或跳过 case11.

set -u

DEV=${1:-0}
QUICK=0
if [ "${2:-}" = "-q" ]; then
    QUICK=1
fi
MULT=${ROUND_MULTIPLIER:-1}
R_FULL=$((10 * MULT))          # 全核轮数
R_SINGLE=1                     # 单核最小化轮数
REPEAT=$((100 * MULT))         # kernel 内重复
# ST case(case9-11)两档: 默认 --sample 8 快速档(每轮每核 8 个 64KB 窗口); ST_FULL=1 全量比对档
ST_SAMPLE=8
if [ "${ST_FULL:-0}" = "1" ]; then
    ST_SAMPLE=0
fi
# ST 复现轮数: -r 100 对齐 ST 压测 RunTurn=100(轮数大、kernel 每轮数秒, ST_MULT 可调压)
ST_MULT=${ST_MULT:-1}
R_ST=$((100 * ST_MULT))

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
} > "${OUT}/env.txt" 2>&1

echo "[collect] output dir: ${OUT}"

# ------------------------- 逐 case 执行(打屏 + 落盘) -------------------------
# 首验顺序: 0(DMA) -> 1(Vector) -> 3(装载环回,先单核) -> 2(Cube,先单核) -> 4(Nd2Nz,先单核)
run_case()
{
    local name="$1"; shift
    local log="${OUT}/consoles/${name}.log"
    echo ""
    echo "================ [collect] ${name} : $* ================"
    "${APP_BUILD}" -d "${DEV}" "$@" 2>&1 | tee "${log}"
    local rc=${PIPESTATUS[0]}
    echo "[collect] ${name} exit=${rc}"
    # err.log 备份(漂移明细; 每次运行会被清空, 必须及时转移)
    if [ -f "${SCRIPT_DIR}/err.log" ]; then
        mkdir -p "${OUT}/err/${name}"
        cp "${SCRIPT_DIR}/err.log" "${OUT}/err/${name}/err.log"
    fi
    echo "${name} exit=${rc}" >> "${OUT}/summary.txt"
    if [ "${rc}" != "0" ]; then
        echo "  (drifts detected: ${name} err.log copied to ${OUT}/err/${name}/)"
    fi
    return "${rc}"
}

run_case "case0_dma"        -c 0 -r "${R_FULL}"  --repeat "${REPEAT}"
run_case "case1_dequant"    -c 1 -r "${R_FULL}"  --repeat "${REPEAT}"
run_case "case5_strided"    -c 5 -r "${R_FULL}"  --repeat "${REPEAT}"
if [ "${QUICK}" -eq 0 ]; then
    run_case "case3_load_s1"  -c 3 -r "${R_SINGLE}" --repeat 1     --cores 1
    run_case "case3_load"     -c 3 -r "${R_FULL}"  --repeat "${REPEAT}"
    run_case "case2_mmad_s1"  -c 2 -r "${R_SINGLE}" --repeat 1     --cores 1
    run_case "case2_mmad"     -c 2 -r "${R_FULL}"  --repeat "${REPEAT}"
    run_case "case4_nd2nz_s1" -c 4 -r "${R_SINGLE}" --repeat 1     --cores 1
    run_case "case4_nd2nz"    -c 4 -r "${R_FULL}"  --repeat "${REPEAT}"
    run_case "case6_ncdhw_s1" -c 6 -r "${R_SINGLE}" --repeat 1     --cores 1
    run_case "case6_ncdhw"    -c 6 -r "${R_FULL}"  --repeat "${REPEAT}"
    run_case "case8_mini_s1"  -c 8 -r "${R_SINGLE}" --repeat 1     --cores 1
    run_case "case8_mini"     -c 8 -r "${R_FULL}"  --repeat "${REPEAT}"
    run_case "case7_direct"   -c 7 -r "${R_FULL}"  --repeat "${REPEAT}"
    # case2 dtype 变体(fp 通路分解定位, 先单核首验再全核; 快速模式跳过)
    run_case "case2_fp16_s1"  -c 2 -r "${R_SINGLE}" --repeat 1     --cores 1 --dtype fp16
    run_case "case2_fp16"     -c 2 -r "${R_FULL}"  --repeat "${REPEAT}" --dtype fp16
    run_case "case2_bf16_s1"  -c 2 -r "${R_SINGLE}" --repeat 1     --cores 1 --dtype bf16
    run_case "case2_bf16"     -c 2 -r "${R_FULL}"  --repeat "${REPEAT}" --dtype bf16
    run_case "case2_fp32_s1"  -c 2 -r "${R_SINGLE}" --repeat 1     --cores 1 --dtype fp32
    run_case "case2_fp32"     -c 2 -r "${R_FULL}"  --repeat "${REPEAT}" --dtype fp32
    # case9-11: ST 形态复现主力(默认 --sample 8 快速档; ST_FULL=1 全量档; -r 对齐 ST RunTurn 口径)
    run_case "case9_st_fp16"  -c 9 -r "${R_ST}" --sample "${ST_SAMPLE}"
    run_case "case10_st_bf16" -c 10 -r "${R_ST}" --sample "${ST_SAMPLE}"
    run_case "case11_st_fp32" -c 11 -r "${R_ST}" --sample "${ST_SAMPLE}"
else
    run_case "case3_load"     -c 3 -r "${R_FULL}"  --repeat "${REPEAT}"
    run_case "case2_mmad"     -c 2 -r "${R_FULL}"  --repeat "${REPEAT}"
    run_case "case4_nd2nz"    -c 4 -r "${R_FULL}"  --repeat "${REPEAT}"
    run_case "case6_ncdhw"    -c 6 -r "${R_FULL}"  --repeat "${REPEAT}"
    run_case "case8_mini"     -c 8 -r "${R_FULL}"  --repeat "${REPEAT}"
    run_case "case7_direct"   -c 7 -r "${R_FULL}"  --repeat "${REPEAT}"
    run_case "case9_st_fp16"  -c 9 -r "${R_ST}" --sample "${ST_SAMPLE}"
    run_case "case10_st_bf16" -c 10 -r "${R_ST}" --sample "${ST_SAMPLE}"
    run_case "case11_st_fp32" -c 11 -r "${R_ST}" --sample "${ST_SAMPLE}"
fi

# ------------------------- 汇总 + 打包 -------------------------
echo "================ [collect] SUMMARY ================"
grep -H "FINAL:" "${OUT}"/consoles/*.log
{
    echo "==== FINAL per case ===="
    grep -H "FINAL:" "${OUT}"/consoles/*.log
    echo "==== DRIFT cores per case ===="
    grep -H "baseline=DRIFT" "${OUT}"/consoles/*.log | head -50
} >> "${OUT}/summary.txt"

tar czf "${SCRIPT_DIR}/probe_collect_${TS}.tar.gz" -C "${OUT}" .
echo ""
echo "[collect] ALL DONE. 采集包: ${SCRIPT_DIR}/probe_collect_${TS}.tar.gz ($(du -sh "${SCRIPT_DIR}/probe_collect_${TS}.tar.gz" | cut -f1))"
echo "[collect] 拿走这一个 tar 即可(consoles/err/env/summary 全在内)."
