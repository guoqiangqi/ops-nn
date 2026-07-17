#!/usr/bin/env bash
set -euo pipefail

CASE_DTYPE=float32
CASE_ROWS=4096
CASE_CLASSES=1024
case_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DEVICE_ID=${DEVICE_ID:-0}
status_file=${CASE_STATUS_FILE:-"${case_dir}/output/stage_status.env"}
write_status() { printf "%s=%s\n" "$1" "$2" >> "${status_file}"; }

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    if [[ -n "${ASCEND_INSTALL_PATH:-}" ]]; then
        export ASCEND_HOME_PATH=${ASCEND_INSTALL_PATH}
    else
        echo "[ERROR] source the CANN environment or set ASCEND_HOME_PATH" >&2
        exit 1
    fi
fi
if [[ "${ASCEND_HOME_PATH}" == *cann-9.0.0-beta.2* ]] || env | grep -E '^(PATH|LD_LIBRARY_PATH|PYTHONPATH)=' | grep -q 'cann-9.0.0-beta.2'; then
    echo "[ERROR] beta.2 contamination detected" >&2
    exit 1
fi
custom_env="${ASCEND_HOME_PATH}/opp/vendors/custom_nn/bin/set_env.bash"
if [[ ! -f "${custom_env}" ]]; then
    echo "[ERROR] custom OPP environment not found: ${custom_env}" >&2
    exit 1
fi
set +u
source "${custom_env}"
set -u
export DEVICE_ID

printf '[INFO] case=%s dtype=%s shape=[%s,%s] device=%s\n' "$(basename "${case_dir}")" "${CASE_DTYPE}" "${CASE_ROWS}" "${CASE_CLASSES}" "${DEVICE_ID}"
printf '[INFO] ASCEND_HOME_PATH=%s\n[INFO] ASCEND_CUSTOM_OPP_PATH=%s\n' "${ASCEND_HOME_PATH}" "${ASCEND_CUSTOM_OPP_PATH:-}"

cd "${case_dir}"
rm -rf build input output
mkdir -p output
printf "generate_exit=\ncmake_exit=\nbuild_exit=\nrun_exit=\n" > "${status_file}"
if python3 gen_data.py; then write_status generate_exit 0; else rc=$?; write_status generate_exit "${rc}"; exit "${rc}"; fi
if cmake -S . -B build -DASCEND_HOME_PATH="${ASCEND_HOME_PATH}"; then write_status cmake_exit 0; else rc=$?; write_status cmake_exit "${rc}"; exit "${rc}"; fi
if cmake --build build --parallel "${BUILD_JOBS:-$(nproc)}"; then write_status build_exit 0; else rc=$?; write_status build_exit "${rc}"; exit "${rc}"; fi
if [[ "${SKIP_LDD:-0}" != "1" ]]; then
    ldd build/execute_test_op
fi
if (cd build && ./execute_test_op) &&
   python3 verify_result.py "${CASE_DTYPE}" output/npu_loss.bin output/golden_loss.bin --name loss | tee output/loss_metrics.json &&
   python3 verify_result.py "${CASE_DTYPE}" output/npu_backprop.bin output/golden_backprop.bin --name backprop | tee output/backprop_metrics.json; then
    write_status run_exit 0
else
    rc=$?
    write_status run_exit "${rc}"
    exit "${rc}"
fi
printf '[PASS] %s\n' "$(basename "${case_dir}")"
