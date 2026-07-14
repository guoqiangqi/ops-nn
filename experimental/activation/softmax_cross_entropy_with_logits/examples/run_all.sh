#!/usr/bin/env bash
set -uo pipefail
root_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
log_dir=${EXAMPLES_LOG_DIR:-"${root_dir}/acceptance_logs"}
mkdir -p "${log_dir}"
summary="${log_dir}/results.csv"
echo 'case_id,shape,dtype,generate_exit,cmake_exit,build_exit,run_exit,loss_max_abs_error,backprop_max_abs_error,nan_count,inf_count,result' > "${summary}"
overall=0
case_dirs=("${root_dir}/AclNNInvocationNaive" "${root_dir}"/AclNNInvocation_*)
for case_dir in "${case_dirs[@]}"; do
    [[ -d "${case_dir}" ]] || continue
    case_id=$(basename "${case_dir}")
    log="${log_dir}/${case_id}.log"
    echo "[INFO] running ${case_id}" | tee "${log}"
    if DEVICE_ID="${DEVICE_ID:-0}" bash "${case_dir}/run.sh" >>"${log}" 2>&1; then
        result=PASS
    else
        result=FAIL
        overall=1
    fi
    dtype=$(awk -F= '/^CASE_DTYPE=/{print $2}' "${case_dir}/run.sh")
    rows=$(awk -F= '/^CASE_ROWS=/{print $2}' "${case_dir}/run.sh")
    classes=$(awk -F= '/^CASE_CLASSES=/{print $2}' "${case_dir}/run.sh")
    status_file="${case_dir}/output/stage_status.env"
    generate_exit=$(awk -F= '/^generate_exit=[0-9]+/{value=$2} END{print value}' "${status_file}" 2>/dev/null || true)
    cmake_exit=$(awk -F= '/^cmake_exit=[0-9]+/{value=$2} END{print value}' "${status_file}" 2>/dev/null || true)
    build_exit=$(awk -F= '/^build_exit=[0-9]+/{value=$2} END{print value}' "${status_file}" 2>/dev/null || true)
    run_exit=$(awk -F= '/^run_exit=[0-9]+/{value=$2} END{print value}' "${status_file}" 2>/dev/null || true)
    loss=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["max_abs_error"])' "${case_dir}/output/loss_metrics.json" 2>/dev/null || echo '')
    backprop=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["max_abs_error"])' "${case_dir}/output/backprop_metrics.json" 2>/dev/null || echo '')
    nan=$(python3 -c 'import json,sys; print(sum(json.load(open(p))["nan_count"] for p in sys.argv[1:]))' "${case_dir}/output/loss_metrics.json" "${case_dir}/output/backprop_metrics.json" 2>/dev/null || echo '')
    inf=$(python3 -c 'import json,sys; print(sum(json.load(open(p))["inf_count"] for p in sys.argv[1:]))' "${case_dir}/output/loss_metrics.json" "${case_dir}/output/backprop_metrics.json" 2>/dev/null || echo '')
    printf '%s,%sx%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "${case_id}" "${rows}" "${classes}" "${dtype}" "${generate_exit}" "${cmake_exit}" "${build_exit}" "${run_exit}" "${loss}" "${backprop}" "${nan}" "${inf}" "${result}" >> "${summary}"
    echo "[${result}] ${case_id}"
done
exit "${overall}"
