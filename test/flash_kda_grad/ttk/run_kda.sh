#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

#
# flash_kda_grad × TTK —— 日常跑测脚本（风格对齐 ops-transformer 的 QBSA 脚本）
#
#   ./run_kda.sh                 # 默认：全部用例按 TTK cross_check L2 验收，出 CSV
#   ./run_kda.sh validate        # 只校验 CSV/签名，不下设备
#   ./run_kda.sh list            # 列用例
#   ./run_kda.sh exec            # 只执行不比 golden（= QBSA 的 findbug 跑法）
#   ./run_kda.sh l2              # 严格 L2 档（cross_check L2，需要 XPU）
#   ./run_kda.sh xpu             # 只起 XPU 三方服务（CPU 当三方）
#   ./run_kda.sh dump            # 只生成输入+golden 并落盘（--no-prof，配 manual-data-dirs）
#   ./run_kda.sh replay          # 用已落盘的 manual data 复跑，不重算 golden
#
# 常用环境变量（都可前缀覆盖）：
#   KDA_CASE=bnsd_s130        只跑一条（等价 -t）
#   KDA_OUT=/tmp/x.csv        结果 CSV（默认 ./kda_result.csv）
#   KDA_PC=2                  每卡进程数（默认 1，长编译算子建议 1）
#   KDA_PROF=true             打开 msprof（本机解析器有问题，默认关）
#   KDA_RUN=3                 每例执行次数（默认 1）
#   KDA_ROOT / KDA_ASSETS / KDA_CASES / TTK_REPO / KDA_PY / KDA_XPU_PORT
#
# 用法示例：
#   KDA_CASE=bnsd_s130 ./run_kda.sh             # 单例快速迭代
#   KDA_PROF=true ./run_kda.sh exec             # 带 profiling 的纯执行
#   KDA_CASE=bnsd_negeig ./run_kda.sh dump      # 落盘该例的输入/golden
set -uo pipefail          # 故意不加 -e：ttk 退出码非 0 时仍要看到汇总和结果文件

# ─────────────────────────── 1. 路径与开关 ───────────────────────────
export KDA_ROOT=${KDA_ROOT:-/home/c00947324/CODE/cannbot-dsl_1883}
export KDA_ASSETS=${KDA_ASSETS:-${KDA_ROOT}/test/flash_kda_grad/ttk}
export KDA_CASES=${KDA_CASES:-${KDA_ASSETS}/cases/cases_bnsd.csv}
export KDA_MANUAL_DATA=${KDA_MANUAL_DATA:-/home/c00947324/tests/KDA_RES_SELF}
export TTK_REPO=${TTK_REPO:-/home/c00947324/CODE/ops-test-kit}
export KDA_PY=${KDA_PY:-/opt/conda/envs/wk_py312/bin/python3}
export KDA_XPU_PORT=${KDA_XPU_PORT:-9090}

export KDA_CASE=${KDA_CASE:-}
export KDA_OUT=${KDA_OUT:-${PWD}/kda_result.csv}
export KDA_PC=${KDA_PC:-1}
export KDA_RUN=${KDA_RUN:-1}
export KDA_PROF=${KDA_PROF:-false}

MODE=${1:-run}
shift || true

# api_name / third_party 都在资产包里，worker 与 XPU server 都要能 import
export PYTHONPATH=${KDA_ASSETS}:${PYTHONPATH:-}

# ─────────────────────────── 2. 环境 ───────────────────────────
# 必须 source CANN：否则 torch 导入时 torch_npu 自动加载失败
# 注意：CANN 的 set_env.sh 里有未定义变量引用，必须临时关掉 set -u
if [ -z "${ASCEND_HOME_PATH:-}" ] && [ -f /usr/local/Ascend/cann/set_env.sh ]; then
    set +u
    # shellcheck disable=SC1091
    source /usr/local/Ascend/cann/set_env.sh
    set -u
fi

[ -f "${TTK_REPO}/ttk/__init__.py" ] || {
    echo "ERROR: ${TTK_REPO}/ttk 不存在（ttk 包没装好或被清理了）" >&2
    echo "       恢复：cd $(dirname "${TTK_REPO}") && tar -xzf /tmp/ttk-pkg.tgz -C ${TTK_REPO}" >&2
    exit 2
}
cd "${TTK_REPO}" || exit 2
[ -x "${KDA_PY}" ] || { echo "ERROR: python 不存在: ${KDA_PY}（可用 KDA_PY=... 覆盖）" >&2; exit 2; }

CONF=/tmp/kda_ttk_${KDA_XPU_PORT}.yaml
printf 'remote:\n  endpoints:\n    - host: 127.0.0.1\n      port: %s\n' "${KDA_XPU_PORT}" > "${CONF}"

# ─────────────────────── 3. 公共 ttk 参数（对齐 QBSA 脚本）───────────────────────
TTK_ARGS=(
    -i "${KDA_CASES}"
    --pc "${KDA_PC}"
    --proc-no-reuse
    --proc-timeout 3000
    --warmup=false
    --run "${KDA_RUN}"
    -o "${KDA_OUT}"
)
[ -n "${KDA_CASE}" ] && TTK_ARGS+=(-t "${KDA_CASE}")
[ "${KDA_PROF}" = "true" ] || TTK_ARGS+=(--task-prof false)

# ─────────────────────────── 4. 辅助 ───────────────────────────
ensure_xpu() {
    if pgrep -f "xpu_server --port ${KDA_XPU_PORT}" >/dev/null 2>&1; then
        echo "[xpu] 已在运行 (127.0.0.1:${KDA_XPU_PORT})"
        return 0
    fi
    echo "[xpu] 启动 127.0.0.1:${KDA_XPU_PORT} (CPU 作为三方)"
    PYTHONPATH="${KDA_ASSETS}" setsid nohup "${KDA_PY}" \
        -m ttk.remote.server.xpu_server --port "${KDA_XPU_PORT}" \
        > "/tmp/xpu_${KDA_XPU_PORT}.log" 2>&1 < /dev/null &
    for _ in $(seq 1 30); do
        sleep 1
        if pgrep -f "xpu_server --port ${KDA_XPU_PORT}" >/dev/null 2>&1; then
            echo "[xpu] ok，日志 /tmp/xpu_${KDA_XPU_PORT}.log"
            return 0
        fi
    done
    echo "ERROR: xpu-server 启动失败，见 /tmp/xpu_${KDA_XPU_PORT}.log" >&2
    return 1
}

banner() {
    cat <<EOF
──────────────────────────────────────────────────────────────
 mode      : ${MODE}
 cases     : ${KDA_CASES}
 spec      : ${SPEC:-（未加载）}
 case(-t)  : ${KDA_CASE:-<all>}
 result    : ${KDA_OUT}
 python    : ${KDA_PY}
 ttk root  : ${TTK_REPO}
──────────────────────────────────────────────────────────────
EOF
}

# $1 = 插件（可空），其余透传给 ttk
run_ttk() {
    local plugin=$1; shift
    banner
    local cmd=("${KDA_PY}" -m ttk e2e "${TTK_ARGS[@]}" "$@")
    [ -n "${plugin}" ] && cmd+=(--plugin "${plugin}")
    echo "+ ${cmd[*]}"
    "${cmd[@]}"; local rc=$?
    echo
    if [ -f "${KDA_OUT}" ]; then
        echo "[result] ${KDA_OUT}"
        grep -E '^[^,]+,flash_kda_grad_ttk\.npu,' "${KDA_OUT}" 2>/dev/null | cut -d, -f1,3 | tail -8
    fi
    return ${rc}
}

# ─────────────────────────── 5. 分派 ───────────────────────────
case "${MODE}" in
validate)
    banner
    exec "${KDA_PY}" -m ttk e2e -i "${KDA_CASES}" --validate "$@"
    ;;
list)
    exec "${KDA_PY}" -m ttk list -i "${KDA_CASES}"
    ;;
xpu)
    ensure_xpu
    ;;
run|l2)
    # 使用 spec.py 声明的 TTK cross_check L2，不覆盖框架默认门限。
    SPEC="${KDA_ASSETS}/flash_kda_grad_ttk/spec.py"
    ensure_xpu || exit 3
    run_ttk "${SPEC}" --config "${CONF}" "$@"
    ;;
exec)
    # 只执行、不算 golden（QBSA 的 findbug 跑法）：验证能否跑通、看耗时
    SPEC="${KDA_ASSETS}/flash_kda_grad_ttk/spec.py"
    run_ttk "${SPEC}" --golden-mode Disable "$@"
    ;;
dump)
    # 只生成输入+golden 并落盘，供 replay / 离线分析
    SPEC="${KDA_ASSETS}/flash_kda_grad_ttk/spec.py"
    mkdir -p "${KDA_MANUAL_DATA}"
    banner
    echo "+ --no-prof --dump in,golden --manual-data-dirs ${KDA_MANUAL_DATA}"
    exec "${KDA_PY}" -m ttk e2e "${TTK_ARGS[@]}" --plugin "${SPEC}" \
        --no-prof --dump in,golden --dump-format bin \
        --manual-data-dirs "${KDA_MANUAL_DATA}" "$@"
    ;;
replay)
    # 用已落盘的 manual data 按 L2 复跑（golden 也从盘上读，不重算）
    SPEC="${KDA_ASSETS}/flash_kda_grad_ttk/spec.py"
    ensure_xpu || exit 3
    run_ttk "${SPEC}" --config "${CONF}" \
        --manual-data-dirs "${KDA_MANUAL_DATA}" "$@"
    ;;
*)
    echo "unknown mode: ${MODE}" >&2
    sed -n '5,30p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
