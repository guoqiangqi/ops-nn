#!/bin/bash
# Chunked spec runner: 将 spec_cases.txt 切成固定大小的分片，每片以「全新进程」调用
# test_aclnn_fused_sgd --spec，聚合各片 RESULT 行。
#
# 动机：单一父进程连续 fork 数百个 NPU 子进程后，父进程侧累积的 ACL/driver 状态
# （句柄 / driver 上下文）会在约 50 例后触发父进程崩溃（子进程隔离已保证单例崩溃不
# 传播，但父进程自身的长期累积仍是薄弱点）。按分片重启父进程可彻底规避该累积，
# 不改动算子业务逻辑，仅为测试执行侧的健壮性封装。
#
# 用法: bash run_spec_chunked.sh [spec_file] [chunk_size]
# 注意：不使用 `set -u`——算子包 set_env.bash 引用未定义的 ASCEND_CUSTOM_OPP_PATH，
# 在 nounset 下会中断脚本。预置空值以兼容，同时保持无 nounset。
export ASCEND_CUSTOM_OPP_PATH="${ASCEND_CUSTOM_OPP_PATH:-}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPEC="${1:-${SCRIPT_DIR}/spec_cases.txt}"
CHUNK="${2:-25}"
BIN="${SCRIPT_DIR}/build-real/test_aclnn_fused_sgd"
OUT="${SCRIPT_DIR}/results/st_full_run.log"
RESLINES="${SCRIPT_DIR}/results/result_lines.txt"

# 环境：CANN + 本地定制算子包（ASCEND_CUSTOM_OPP_PATH 关键，否则 561103）
source /home/developer/Ascend/cann-9.0.0-beta.2/set_env.sh 2>/dev/null || true
if [ -f "${SCRIPT_DIR}/custom_opp_install/vendors/custom_nn/bin/set_env.bash" ]; then
    source "${SCRIPT_DIR}/custom_opp_install/vendors/custom_nn/bin/set_env.bash"
fi

mkdir -p "${SCRIPT_DIR}/results"
: > "${OUT}"
: > "${RESLINES}"

total=$(grep -c '' "${SPEC}")
echo "chunked runner: spec=${SPEC} total=${total} chunk=${CHUNK}" | tee -a "${OUT}"

tmpdir="$(mktemp -d)"
split -l "${CHUNK}" -d -a 3 "${SPEC}" "${tmpdir}/chunk_"
idx=0
for cf in "${tmpdir}"/chunk_*; do
    idx=$((idx+1))
    echo "==== chunk ${idx}: $(basename "$cf") ($(grep -c '' "$cf") cases) ====" | tee -a "${OUT}"
    # 每片全新进程；子进程 fork 隔离仍在各分片内生效
    stdbuf -oL "${BIN}" --spec "$cf" >> "${OUT}" 2>&1
done
rm -rf "${tmpdir}"

grep '^RESULT ' "${OUT}" > "${RESLINES}"
npass=$(awk '$3=="PASS"' "${RESLINES}" | wc -l)
nfail=$(awk '$3=="FAIL"' "${RESLINES}" | wc -l)
nres=$(grep -c '' "${RESLINES}")
echo "======================================" | tee -a "${OUT}"
echo "聚合结果: RESULT=${nres} PASS=${npass} FAIL=${nfail} (期望 total=${total})" | tee -a "${OUT}"
echo "======================================" | tee -a "${OUT}"
[ "${nres}" -eq "${total}" ] && [ "${nfail}" -eq 0 ]
