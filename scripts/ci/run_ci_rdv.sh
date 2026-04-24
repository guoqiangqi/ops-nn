#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set -euo pipefail

readonly SUPPORT_COMPUTE_UNIT_SHORT=("ascend031" "ascend035" "ascend310b" "ascend310p" "ascend910_93" "ascend950" "ascend910b" "ascend910" "kirinx90" "kirin9030" "mc62cm12a")

declare -A SOC_TO_ARCH
SOC_TO_ARCH=(["ascend910b"]="arch22" ["ascend950"]="arch35")

print_msg() {
    local msg="$1"
    local date_time
    date_time=$(date +%Y-%m-%d/%H.%M.%S)
    echo "[INFO]${date_time}: ${msg}"
}

run_ttk_test() {
    local case_path="$1"
    local ops_test_path="$2"
    
    if [[ ! -d "${case_path}" ]]; then
        return 0
    fi
    
    cd "${case_path}" || return 1
    
    for case_csv in *.csv; do
        if [[ ! -f "${case_csv}" ]]; then
            continue
        fi
        
        local testcase_name="${case_csv%.csv}"
        local case_csv_path="${case_path}/${case_csv}"
        
        echo "testcase_name:${testcase_name}"
        echo "case_csv:${case_csv}"
        
        cd "${ttk_path}" || return 1
        
        echo "cd ${ttk_path}; bash run.sh ${case_csv_path} ${testcase_name}_result.csv -c=true -d=false --proc-no-reuse --overflow-mode=1 | tee ${testcase_name}_run.log"
        python3 -m ttk kernel -i "${case_csv_path}" --plugin  "${ops_test_path}"  | tee "${testcase_name}_run.log"
        
        mkdir -p "${log_path}/${op_name}/${testcase_name}"
        cp "${ttk_path}"/*.csv "${log_path}/${op_name}/${testcase_name}/"
        cp "${ttk_path}"/*.log "${log_path}/${op_name}/${testcase_name}/"
        rm -f "${ttk_path}"/*.csv "${ttk_path}"/*.log
    done
}

run_test() {
    local soc_version="$1"
    local op_type="$2"
    local op_name="$3"

    print_msg "===soc_version:${soc_version}"
    print_msg "===op_type:${op_type}"
    print_msg "===op_name:${op_name}"
    local ops_test_path="${framework_path}/${op_type}/${op_name}/tests/"
    local st_path="${ops_test_path}/st/"
    echo "st_path:${st_path}"
    
    if [[ -d "${st_path}" ]]; then
        run_ttk_test "${st_path}" "${ops_test_path}"
        
        local arch="${SOC_TO_ARCH[${soc_version}]:-}"
        if [[ -z "${arch}" ]]; then
            print_msg "No specific case with soc_version:${soc_version}"
        else
            local specific_st_path="${code_path}/tests/${arch}"
            run_ttk_test "${specific_st_path}" "${ops_test_path}"
        fi
    else
        print_msg "No st test cases for op_name:${op_name}"
    fi
}

check_result() {
    local soc_version="$1"
    local op_type="$2"
    local op_name="$3"

    echo "op_type:${op_type}"
    echo "op_name:${op_name}"
    
    local output
    output=$(python3 "${framework_path}/scripts/ci/check_ttk_res.py" "${soc_version}" "${op_type}" "${op_name}" "${framework_path}/scripts/ci/log/")
    local last_line
    last_line=$(echo "${output}" | tail -n 1)
    
    if echo "${last_line}" | grep -q "ttk check success"; then
        print_msg "${op_name} check result: pass"
        return 0
    else
        print_msg "${op_name} check result: fail"
        return 1
    fi
}

framework_path="$(cd "$(dirname "$0")/../.." && pwd)"
log_path="${framework_path}/scripts/ci/log"
ttk_path="${framework_path}/build/third_party/ops-test-kit/"

rm -rf "${log_path:?}"/*
mkdir -p "${log_path}"

if [[ ! -d "${ttk_path}" ]]; then
    print_msg "ttk_path does not exist, please check if the path is correct."
    echo "check ttk_path failed" > "${log_path}/result.log"
    exit 1
fi

print_msg "ttk_path:${ttk_path}"
print_msg "start run rdv test"

case $# in
    0)
        soc_version="ascend910b"
        op_name_list="mat_mul_v3"
        ;;
    1)
        soc_version="$1"
        op_name_list="mat_mul_v3"
        ;;
    2)
        soc_version="$1"
        op_name_list="$2"
        ;;
    *)
        echo "Usage: bash run_ci_rdv.sh [soc_version] [op_name_list]"
        echo "Example: bash run_ci_rdv.sh ascend910b mat_mul_v3"
        echo "Example: bash run_ci_rdv.sh ascend910b mat_mul_v3,conv2d_v2"
        exit 1
        ;;
esac

echo "soc_version:${soc_version}"
echo "op_name_list:${op_name_list}"

IFS=',' read -r -a op_name_array <<< "${op_name_list}"

source /usr/local/Ascend/cann/set_env.sh

result_flag=0
for op_name in "${op_name_array[@]}"; do
    code_path=$(find "${framework_path}" -type d -name "${op_name}" -not -path "*/build/*" | head -1)
    
    if [[ -z "${code_path}" ]]; then
        print_msg "Cannot find op directory for ${op_name}"
        result_flag=1
        continue
    fi
    
    echo "framework_path:${framework_path}"
    echo "code_path:${code_path}"
    subdir_path=$(realpath "${code_path}")
    echo "subdir_path:${subdir_path}"
    op_type=$(basename "$(dirname "${subdir_path}")")
    echo "op_type:${op_type}"
    
    run_test "${soc_version}" "${op_type}" "${op_name}"
    check_result "${soc_version}" "${op_type}" "${op_name}" || result_flag=1
done

if [[ ${result_flag} -ne 0 ]]; then
    print_msg "some cases check failed, please check the log for details."
    exit 1
else
    print_msg "all cases check passed."
    exit 0
fi