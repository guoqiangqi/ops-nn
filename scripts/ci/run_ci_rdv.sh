# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
#!/bin/bash

SUPPORT_COMPUTE_UNIT_SHORT=("ascend031" "ascend035" "ascend310b" "ascend310p" "ascend910_93" "ascend950" "ascend910b" "ascend910" "kirinx90" "kirin9030" "mc62cm12a")

declare -A SOC_TO_ARCH
SOC_TO_ARCH=(["ascend910b"]="arch22" ["ascend950"]="arch35" )

print_msg() { 
    msg=$1
    date_time=`date +%Y-%m-%d/%H.%M.%S`
    echo "[INFO]$date_time: $msg"
}

do_ttk_test() {
    case_path=$1
    if [ -d "$case_path" ]; then
        cd $case_path
        for case_csv in *.csv; do
            if [ -f "$case_csv" ]; then
                testcase_name=${case_csv%.csv}
                case_csv_path="$case_path/$case_csv"
                echo "testcase_name:${testcase_name}"
                echo "case_csv:$case_csv"
                cd $ttk_path
                git checkout rdv_ci
                echo "cd $ttk_path; bash run.sh $case_csv_path ${testcase_name}_result.csv -c=true -d=false --proc-no-reuse --overflow-mode=1 | tee ${testcase_name}_run.log"
                bash run.sh $case_csv_path ${testcase_name}_result.csv -c=true -d=false --proc-no-reuse --overflow-mode=1 | tee ${testcase_name}_run.log
                mkdir -p $log_path/${op_name}/${testcase_name}
                cp $ttk_path/*.csv $log_path/${op_name}/${testcase_name}
                cp $ttk_path/*.log $log_path/${op_name}/${testcase_name}
                rm -f $ttk_path/*.csv
                rm -f $ttk_path/*.log
            fi
        done
    fi
}


do_test() {
    soc_version=$1
    op_name=$2
    print_msg "op_name:$op_name"
    st_path=$framework_path/$op_type/$op_name/tests/st/
    echo "st_path:$st_path"
    if [ -d "$st_path" ]; then
        do_ttk_test $st_path
        if [[ "${SOC_TO_ARCH[${soc_version}]}x" == "x" ]]; then
            print_msg "No specific case with soc_version:$soc_version"
        else
            specific_st_path=$code_path/tests/${SOC_TO_ARCH[${soc_version}]}
            do_ttk_test $specific_st_path
        fi
    else
        print_msg "No st test cases for op_name:$op_name"
    fi
}

check_res() {
    soc_version=$1
    op_name=$2
    echo "op_type:$op_type"
    echo "op_name:$op_name"
    output=$(python3 $framework_path/scripts/ci/check_ttk_res.py $soc_version $op_type $op_name ${framework_path}/scripts/ci/log/)
    last_line=$(echo "$output" | tail -n 1)
    if echo "$last_line" | grep -q "ttk check success"; then
        print_msg "$op_name check result: pass"
        return 0
    else
        print_msg "$op_name check result: fail"
        return 1
    fi
}

framework_path=$(cd "$(dirname "$0")";cd ../../; pwd)
log_path=$framework_path/scripts/ci/log
rm -r $log_path/*

ttk_path=$framework_path/build/third_party/opstest/ttk
if [ -d "$ttk_path" ]; then
    print_msg "ttk_path:$ttk_path"
else
    print_msg "ttk_path does not exist, please check if the path is correct."
    echo "check ttk_path failed" > $log_path/result.log
    exit 1
fi

print_msg "start run rdv test"

if [ $# -ge 0 ]; then
    soc_version="ascend910b"
    op_name_list="mat_mul_v3"
elif [ $# -eq 1 ]; then
    soc_version=$1
    op_name_list="mat_mul_v3"
elif [ $# -eq 2 ]; then
    soc_version=$1
    op_name_list=$2
else
    echo "Usage: bash run_ci_rdv.sh [soc_version] [op_name_list]"
    echo "Example: bash run_ci_rdv.sh ascend910b mat_mul_v3"
    echo "Example: bash run_ci_rdv.sh ascend910b mat_mul_v3,conv2d_v2"
    exit 1
fi

echo "soc_version:$soc_version"
echo "op_name_list:$op_name_list"
IFS=',' read -r -a op_name_array <<< "$op_name_list"

source /usr/local/Ascend/cann/set_env.sh
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:/usr/local/Ascend/cann-9.0.0/x86_64-linux/lib64/

result_flag=0
for op_name in "${op_name_array[@]}"; do
    code_path=$(find $framework_path -type d -name "${op_name}")
    subdir_path=$(realpath $code_path)
    op_type=$(basename $(dirname $subdir_path))
    do_test "$soc_version" "$op_name"
    check_res "$soc_version" "$op_name"
    if [ $? -ne 0 ]; then
        result_flag=1
    fi
done

if [ $result_flag -ne 0 ]; then
    print_msg "some cases check failed, please check the log for details."
    exit 1
else
    print_msg "all cases check passed."
    exit 0
fi