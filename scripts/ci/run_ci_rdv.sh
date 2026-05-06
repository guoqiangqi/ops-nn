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

declare -A SOC_TO_ARCH
SOC_TO_ARCH=(["ascend910b"]="arch22" ["ascend950"]="arch35")

dotted_line="----------------------------------------------------------------"
print_msg() {
    local msg="$1"
    local date_time
    date_time=$(date +%Y-%m-%d/%H.%M.%S)
    echo "[INFO]${date_time}: ${msg}" >&2
}

print_error() {
    echo >&2
    echo $dotted_line >&2
    local msg="$1"
    echo -e "\033[31m[ERROR] ${msg}\033[0m" >&2
    echo $dotted_line >&2
    echo >&2
}

print_success() {
    echo >&2
    echo $dotted_line >&2
    local msg="$1"
    echo -e "\033[32m[SUCCESS] ${msg}\033[0m" >&2
    echo $dotted_line >&2
    echo >&2
}

print_warning() {
    echo >&2
    echo $dotted_line >&2
    local msg="$1"
    echo -e "\033[33m[WARNING] ${msg}\033[0m" >&2
    echo $dotted_line >&2
    echo >&2
}

usage() {
    echo "Usage: bash run_ci_rdv.sh [--soc_version=ascend950] [--ops=op1,op2,op3] [--test_type=kernel,aclnn,pta] [--pr_filelist=pr_filelist.txt]"
    echo "       bash run_ci_rdv.sh pr_filelist.txt"
    echo "Options:"
    echo "    --soc_version   (Optional) Specify soc version. Supported: ascend910b, ascend950. If not specified, auto-detect via 'asys info -r=status'."
    echo "    --ops           (Optional) Specify operators to test (comma-separated). If not specified, extract from git diff."
    echo "    --test_type     (Optional) Specify test types to run (comma-separated). Supported: kernel, aclnn, pta. Default: all types."
    echo "    --pr_filelist   (Optional) Path to file containing list of changed files (one per line). If not specified, extract from git diff."
    echo "Examples:"
    echo "    bash run_ci_rdv.sh"
    echo "    bash run_ci_rdv.sh pr_filelist.txt"
    echo "    bash run_ci_rdv.sh --soc_version=ascend950"
    echo "    bash run_ci_rdv.sh --pr_filelist=pr_filelist.txt"
    echo "    bash run_ci_rdv.sh --soc_version=ascend910b --ops=mat_mul_v3,conv2d_v2"
    echo "    bash run_ci_rdv.sh --soc_version=ascend950 --test_type=kernel"
    echo "    bash run_ci_rdv.sh --soc_version=ascend950 --test_type=kernel,aclnn"
}

get_changed_ops() {
    local pr_filelist="$1"
    local base_branch="master"
    local changed_files
    
    if [[ -n "${pr_filelist}" ]]; then
        if [[ ! -f "${pr_filelist}" ]]; then
            print_error "pr_filelist not found: ${pr_filelist}"
            return 1
        fi
        print_msg "Reading changed files from: ${pr_filelist}"
        changed_files=$(cat "${pr_filelist}" | grep -v '^$' | grep -v '^#' || echo "")
    else
        changed_files=$(git diff --name-only "${base_branch}...HEAD" 2>/dev/null || git diff --name-only HEAD~1 HEAD 2>/dev/null || echo "")
    fi
    
    if [[ -z "${changed_files}" ]]; then
        print_msg "No changed files detected"
        return 0
    fi
    
    mkdir -p "${build_path}"
    cd "${build_path}"
    rm -f CMakeCache.txt
    cmake -DENABLE_EXPERIMENTAL=FALSE -DPREPROCESS_ONLY=ON "${framework_path}" >/dev/null 2>&1 || {
        print_error "Failed to run cmake preprocess"
        return 1
    }
    cd "${framework_path}"
    
    local changed_files_tmp="${build_path}/tmp/changed_files_tmp.txt"
    mkdir -p "${build_path}/tmp"
    echo "${changed_files}" > "${changed_files_tmp}"
    
    export BASE_PATH="${framework_path}"
    export BUILD_PATH="${build_path}"
    
    local is_experimental="FALSE"
    
local result
    result=$(python3 "${framework_path}/scripts/util/parse_compile_changed_files.py" "${changed_files_tmp}" "${is_experimental}" 2>&1)
    rm -f "${changed_files_tmp}"
    
    if [[ -z "${result}" ]]; then
        print_msg "No ops detected from changed files"
        return 0
    fi
    
    if [[ "${DEBUG_DEPENDENCIES:-}" == "TRUE" ]]; then
        local reverse_deps=$(echo "${result}" | cut -d':' -f1)
        local compile_deps=$(echo "${result}" | cut -d':' -f2)
        print_msg "Reverse dependencies (ops that depend on changed ops): ${reverse_deps}"
        print_msg "Compile dependencies (ops needed to compile): ${compile_deps}"
    fi
    
    local ops_list=$(echo "${result}" | cut -d':' -f1)
    echo "${ops_list}"
}

download_ops_test_kit() {
    print_msg "Preparing build environment..."
    
    mkdir -p "${build_path}"
    
    local ops_config_file="${build_path}/tmp/ops_config.txt"
    if [[ ! -f "${ops_config_file}" ]]; then
        print_msg "Running cmake to generate ops_config.txt..."
        [ -f "${build_path}/CMakeCache.txt" ] && rm -f "${build_path}/CMakeCache.txt"
        cd "${build_path}"
        cmake -DPREPROCESS_ONLY=ON "${framework_path}" || {
            print_error "Failed to run cmake preprocess"
            exit 1
        }
        print_msg "ops_config.txt generated successfully"
    else
        print_msg "ops_config.txt already exists, skipping cmake"
    fi
    
    if [[ ! -d "${ttk_path}" ]]; then
        print_msg "Downloading ops-test-kit..."
        cd "${build_path}"
        cmake -DPREPROCESS_ONLY=ON "${framework_path}" || {
            print_error "Failed to download ops-test-kit via cmake"
            exit 1
        }
        print_msg "ops-test-kit downloaded successfully"
    else
        print_msg "ops-test-kit already exists, skipping download"
    fi
    
    if [[ ! -d "${ttk_path}" ]]; then
        print_error "ttk_path does not exist after download"
        exit 1
    fi
    
    if [[ ! -f "${ops_config_file}" ]]; then
        print_error "ops_config.txt does not exist"
        exit 1
    fi
}

find_op_code_path() {
    local op_name="$1"
    local code_path=$(find "${framework_path}" -type d -name "${op_name}" -not -path "*/build/*" -not -path "*/.git/*" -not -path "*/build_out/*" | head -1)
    
    if [[ -z "${code_path}" ]]; then
        return 1
    fi
    
    echo "${code_path}"
}

get_op_type() {
    local code_path="$1"
    local subdir_path=$(realpath "${code_path}")
    local op_type=$(basename "$(dirname "${subdir_path}")")
    echo "${op_type}"
}

find_test_cases() {
    local op_name="$1"
    local op_type="$2"
    local arch="$3"
    local test_case_files=()
    
    local st_path="${framework_path}/${op_type}/${op_name}/tests/st"
    
    if [[ ! -d "${st_path}" ]]; then
        [[ "${DEBUG_DEPENDENCIES:-}" == "TRUE" ]] && print_msg "No st test directory found for ${op_name} at ${st_path}"
        return 0
    fi
    
    if [[ -z "${arch}" ]]; then
        [[ "${DEBUG_DEPENDENCIES:-}" == "TRUE" ]] && print_msg "No arch specified for ${op_name}, skipping"
        return 0
    fi
    
    local arch_path="${st_path}/${arch}"
    if [[ ! -d "${arch_path}" ]]; then
        [[ "${DEBUG_DEPENDENCIES:-}" == "TRUE" ]] && print_msg "No arch directory found for ${op_name} at ${arch_path}"
        return 0
    fi
    
    local all_types=("kernel" "aclnn" "pta")
    local search_types=()
    
    if [[ -n "${test_type_list}" ]]; then
        IFS=',' read -r -a search_types <<< "${test_type_list}"
    else
        search_types=("${all_types[@]}")
    fi
    
    for test_type in "${search_types[@]}"; do
        local dir_name="${test_type}"
        if [[ "${arch}" == "arch35" ]]; then
            dir_name="ttk_${test_type}"
        fi
        local type_path="${arch_path}/${dir_name}"
        if [[ -d "${type_path}" ]]; then
            local csv_files=$(find "${type_path}" -maxdepth 1 -name "*.csv" -type f 2>/dev/null)
            for csv_file in ${csv_files}; do
                test_case_files+=("${test_type}:${csv_file}")
            done
        fi
    done
    
    echo "${test_case_files[*]}"
}

get_ops_test_path() {
    local op_name="$1"
    local op_type="$2"
    local ops_test_path="${framework_path}/${op_type}/${op_name}/tests"
    
    if [[ ! -d "${ops_test_path}" ]]; then
        print_msg "No tests directory found for ${op_name} at ${op_type}/${op_name}/tests"
        return 1
    fi
    
    echo "${ops_test_path}"
}

check_precision_status() {
    local result_csv="$1"
    local op_name="$2"
    local testcase_name="$3"
    
    if [[ ! -f "${result_csv}" ]]; then
        print_warning "Result csv file not found: ${result_csv}"
        return 1
    fi
    
    python3 << EOF
import csv
import sys

result_csv = "${result_csv}"
op_name = "${op_name}"
testcase_name = "${testcase_name}"

try:
    with open(result_csv, 'r') as f:
        reader = csv.reader(f)
        headers = next(reader)
        try:
            precision_idx = headers.index('precision_status')
        except ValueError:
            print("[WARNING] precision_status column not found in result csv")
            sys.exit(1)
        
        total_cases = 0
        passed_cases = 0
        failed_info = []
        
        for row in reader:
            if len(row) <= precision_idx:
                continue
            tc_name = row[0]
            status = row[precision_idx]
            total_cases += 1
            
            print(f"[INFO] testcase: {tc_name}, precision_status: {status}")
            
            if status == "PASS":
                passed_cases += 1
            else:
                failed_info.append(f"[FAILED] testcase: {tc_name}, precision_status: {status}")
        
        print(f"[INFO] Precision check summary for {testcase_name}: passed {passed_cases}/{total_cases}")
        
        if failed_info:
            print("\n" + "-" * 64)
            print(f"[ERROR] Precision check failed for {op_name}, testcase: {testcase_name}")
            print("-" * 64)
            for info in failed_info:
                print(info)
            sys.exit(1)
        
        print(f"[INFO] All precision checks passed for {testcase_name}")
        sys.exit(0)
except Exception as e:
    print(f"[ERROR] Failed to parse result csv: {e}")
    sys.exit(1)
EOF

    return $?
}

run_kernel_test() {
    local op_name="$1"
    local test_csv="$2"
    local ops_test_path="$3"
    
    if [[ ! -f "${test_csv}" ]]; then
        print_warning "Test csv file not found: ${test_csv}, skipping this test case"
        return 0
    fi
    
    if [[ ! -d "${ops_test_path}" ]]; then
        print_warning "Plugin directory not found: ${ops_test_path}, skipping this test case"
        return 0
    fi
    
    local testcase_name=$(basename "${test_csv}" .csv)
    local log_op_dir="${log_path}/${op_name}"
    mkdir -p "${log_op_dir}"
    
    print_msg "Running kernel test for ${op_name}, testcase: ${testcase_name}"
    
    cd "${ttk_path}"
    
    local cmd="python3 -m ttk kernel -i ${test_csv} -o ${log_op_dir}/${testcase_name}_result.csv --plugin ${ops_test_path} -d=off -c --warmup=false"
    print_msg "Executing: ${cmd}"
    
    local start_time=$(date +%s)
    ${cmd} 2>&1 | tee "${log_op_dir}/${testcase_name}_run.log" > /dev/null
    local test_failed=${PIPESTATUS[0]}
    local end_time=$(date +%s)
    local elapsed=$((end_time - start_time))
    
    if [[ ${test_failed} -ne 0 ]]; then
        print_error "kernel test failed for ${op_name}, testcase: ${testcase_name}, elapsed: ${elapsed}s"
    else
        print_msg "kernel test completed for ${op_name}, testcase: ${testcase_name}, elapsed: ${elapsed}s"
    fi
    
    local result_csv="${log_op_dir}/${testcase_name}_result.csv"
    echo "${result_csv}"
    
    if [[ ${test_failed} -ne 0 ]]; then
        return 1
    fi
}

run_aclnn_test() {
    local op_name="$1"
    local test_csv="$2"
    local ops_test_path="$3"
    
    local start_time=$(date +%s)
    print_warning "aclnn test not implemented yet for ${op_name}"
    # TODO: 待确定aclnn测试命令后实现
    local end_time=$(date +%s)
    local elapsed=$((end_time - start_time))
    print_msg "aclnn test elapsed: ${elapsed}s"
    return 0
}

run_pta_test() {
    local op_name="$1"
    local test_csv="$2"
    local ops_test_path="$3"
    
    local start_time=$(date +%s)
    print_warning "pta test not implemented yet for ${op_name}"
    # TODO: 待确定pta测试命令后实现
    local end_time=$(date +%s)
    local elapsed=$((end_time - start_time))
    print_msg "pta test elapsed: ${elapsed}s"
    return 0
}

summarize_op_results() {
    local op_name="$1"
    local test_type="$2"
    local result_csvs="$3"
    
    local summary_file="${log_path}/${test_type}_summary.csv"
    local summary_header="op_name,testcase_name,result_csv,status"
    
    if [[ ! -f "${summary_file}" ]]; then
        echo "${summary_header}" > "${summary_file}"
    fi
    
    if [[ -z "${result_csvs}" ]]; then
        return 0
    fi
    
    for result_csv in ${result_csvs}; do
        if [[ ! -f "${result_csv}" ]]; then
            continue
        fi
        
        python3 << EOF
import csv

result_csv = "${result_csv}"
op_name = "${op_name}"
summary_file = "${summary_file}"

try:
    with open(result_csv, 'r') as f:
        reader = csv.reader(f)
        headers = next(reader)
        
        precision_idx = -1
        try:
            precision_idx = headers.index('precision_status')
        except ValueError:
            pass
        
        with open(summary_file, 'a') as out_f:
            for row in reader:
                if len(row) == 0:
                    continue
                tc_name = row[0]
                status = "FAIL"
                
                if precision_idx >= 0 and len(row) > precision_idx:
                    if row[precision_idx] == "PASS":
                        status = "PASS"
                elif precision_idx == -1:
                    status = "PASS"
                
                out_f.write(f"{op_name},{tc_name},{result_csv},{status}\n")
except Exception as e:
    print(f"[ERROR] Failed to process {result_csv}: {e}")
EOF
    done
}

run_single_op_test() {
    local op_name="$1"
    
    print_msg "=== Testing op: ${op_name} ==="
    
    local code_path=$(find_op_code_path "${op_name}")
    if [[ -z "${code_path}" ]]; then
        print_error "Cannot find op directory for ${op_name}"
        return 1
    fi
    
    local op_type=$(get_op_type "${code_path}")
    print_msg "op_type: ${op_type}, op_name: ${op_name}"
    
    local arch="${SOC_TO_ARCH[${soc_version}]:-}"
    if [[ -n "${arch}" ]]; then
        print_msg "soc_version: ${soc_version}, arch: ${arch}"
    fi
    
    local ops_test_path=$(get_ops_test_path "${op_name}" "${op_type}")
    if [[ -z "${ops_test_path}" ]]; then
        print_msg "No tests directory found, skipping ${op_name}"
        return 0
    fi
    
    local test_cases=$(find_test_cases "${op_name}" "${op_type}" "${arch}")
    
    if [[ -z "${test_cases}" ]]; then
        print_msg "No test cases found for ${op_name}"
        return 0
    fi
    
    local result_csvs=()
    local kernel_csvs=()
    local aclnn_csvs=()
    local pta_csvs=()
    local test_case_array=(${test_cases})
    local result_csv
    local testcase_name
    local op_error_flag=0
    
    for test_item in "${test_case_array[@]}"; do
        local test_type=$(echo "${test_item}" | cut -d':' -f1)
        local test_csv=$(echo "${test_item}" | cut -d':' -f2-)
        local test_ret=0
        
        case "${test_type}" in
            kernel)
                result_csv=$(run_kernel_test "${op_name}" "${test_csv}" "${ops_test_path}")
                test_ret=$?
                if [[ ${test_ret} -ne 0 ]]; then
                    op_error_flag=1
                fi
                if [[ -n "${result_csv}" ]]; then
                    kernel_csvs+=("${result_csv}")
                fi
                ;;
            aclnn)
                result_csv=$(run_aclnn_test "${op_name}" "${test_csv}" "${ops_test_path}")
                test_ret=$?
                if [[ ${test_ret} -ne 0 ]]; then
                    op_error_flag=1
                fi
                if [[ -n "${result_csv}" ]]; then
                    aclnn_csvs+=("${result_csv}")
                fi
                ;;
            pta)
                result_csv=$(run_pta_test "${op_name}" "${test_csv}" "${ops_test_path}")
                test_ret=$?
                if [[ ${test_ret} -ne 0 ]]; then
                    op_error_flag=1
                fi
                if [[ -n "${result_csv}" ]]; then
                    pta_csvs+=("${result_csv}")
                fi
                ;;
            *)
                print_warning "Unknown test type: ${test_type}, skipping"
                continue
                ;;
        esac
        
        if [[ -n "${result_csv}" ]]; then
            result_csvs+=("${result_csv}")
        fi
    done
    
    summarize_op_results "${op_name}" "kernel" "${kernel_csvs[*]}"
    summarize_op_results "${op_name}" "aclnn" "${aclnn_csvs[*]}"
    summarize_op_results "${op_name}" "pta" "${pta_csvs[*]}"
    
    for csv in "${result_csvs[@]}"; do
        testcase_name=$(basename "${csv}" _result.csv)
        echo "${op_name}:${testcase_name}:${csv}"
    done
    
    if [[ ${op_error_flag} -ne 0 ]]; then
        return 1
    fi
}

parse_args() {
    ops_list=""
    soc_version=""
    test_type_list=""
    pr_filelist=""
    
    for arg in "$@"; do
        case "${arg}" in
            --ops=*)
                ops_list="${arg#*=}"
                ;;
            --soc_version=*)
                soc_version="${arg#*=}"
                ;;
            --test_type=*)
                test_type_list="${arg#*=}"
                ;;
            --pr_filelist=*)
                pr_filelist="${arg#*=}"
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            -*)
                print_error "Unknown argument: ${arg}"
                usage
                exit 1
                ;;
            *)
                if [[ -z "${pr_filelist}" ]]; then
                    pr_filelist="${arg}"
                else
                    print_error "Multiple pr_filelist arguments: ${pr_filelist} and ${arg}"
                    usage
                    exit 1
                fi
                ;;
        esac
    done
    
    if [[ -n "${pr_filelist}" && ! -f "${pr_filelist}" ]]; then
        print_error "pr_filelist not found: ${pr_filelist}"
        exit 1
    fi
    
    if [[ -n "${test_type_list}" ]]; then
        IFS=',' read -r -a valid_types <<< "kernel,aclnn,pta"
        IFS=',' read -r -a input_types <<< "${test_type_list}"
        for input_type in "${input_types[@]}"; do
            local found=0
            for valid_type in "${valid_types[@]}"; do
                if [[ "${input_type}" == "${valid_type}" ]]; then
                    found=1
                    break
                fi
            done
            if [[ ${found} -eq 0 ]]; then
                print_error "Unsupported test_type: ${input_type}. Supported: kernel, aclnn, pta"
                exit 1
            fi
        done
    fi
    
    local chip_info=$(asys info -r=status 2>/dev/null || echo "")
    local detected_soc=""
    if echo "${chip_info}" | grep -q "Ascend 950"; then
        detected_soc="ascend950"
    elif echo "${chip_info}" | grep -q "Ascend 910"; then
        detected_soc="ascend910b"
    fi
    
    if [[ -z "${soc_version}" ]]; then
        if [[ -z "${detected_soc}" ]]; then
            print_error "Failed to detect SOC version via 'asys info -r=status'. Current environment does not support auto-detection. Please specify --soc_version manually."
            exit 1
        fi
        soc_version="${detected_soc}"
        print_msg "Auto-detected soc_version: ${soc_version}"
    else
        if [[ "${soc_version}" != "ascend910b" && "${soc_version}" != "ascend950" ]]; then
            print_error "Unsupported soc_version: ${soc_version}. Supported: ascend910b, ascend950"
            exit 1
        fi
        
        if [[ -n "${detected_soc}" && "${detected_soc}" != "${soc_version}" ]]; then
            print_error "SOC version mismatch: specified '${soc_version}' but detected '${detected_soc}' from 'asys info -r=status'"
            exit 1
        fi
    fi
    
    print_msg "soc_version: ${soc_version}"
    print_msg "ops_list: ${ops_list:-'auto detect from git diff or pr_filelist'}"
    print_msg "test_type_list: ${test_type_list:-'all types'}"
    if [[ -n "${pr_filelist}" ]]; then
        print_msg "pr_filelist: ${pr_filelist}"
    fi
}

framework_path="$(cd "$(dirname "$0")/../.." && pwd)"
build_path="${framework_path}/build"
log_path="${framework_path}/st/log"
ttk_path="${build_path}/third_party/ops-test-kit"

parse_args "$@"

rm -rf "${log_path:?}"/*
mkdir -p "${log_path}"

download_ops_test_kit

if [[ -z "${ops_list}" ]]; then
    print_msg "Extracting ops from git diff or pr_filelist..."
    ops_list=$(get_changed_ops "${pr_filelist}")
    ops_list=$(echo "${ops_list}" | tr ';' ',')
fi

if [[ -z "${ops_list}" ]]; then
    print_msg "No ops to test"
    exit 0
fi

print_msg "Ops to test: ${ops_list}"

IFS=',' read -r -a op_name_array <<< "${ops_list}"

source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true

all_result_csvs=()
result_flag=0
for op_name in "${op_name_array[@]}"; do
    op_results=$(run_single_op_test "${op_name}") || result_flag=1
    if [[ -n "${op_results}" ]]; then
        while IFS= read -r line; do
            all_result_csvs+=("${line}")
        done <<< "${op_results}"
    fi
done

print_msg "=== Starting precision check for all test cases ==="
precision_flag=0
for result_info in "${all_result_csvs[@]}"; do
    op_name=$(echo "${result_info}" | cut -d':' -f1)
    testcase_name=$(echo "${result_info}" | cut -d':' -f2)
    result_csv=$(echo "${result_info}" | cut -d':' -f3)
    check_precision_status "${result_csv}" "${op_name}" "${testcase_name}" || precision_flag=1
done

if [[ ${result_flag} -ne 0 ]]; then
    print_error "Some tests failed, please check the log for details."
    exit 1
elif [[ ${precision_flag} -ne 0 ]]; then
    print_error "Some precision checks failed, please check the details above."
    exit 1
else
    print_success "All tests and precision checks passed."
    exit 0
fi