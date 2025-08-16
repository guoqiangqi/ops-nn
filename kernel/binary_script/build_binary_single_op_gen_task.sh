#!/bin/bash
# Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
# This File is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
# Please refer to the Licence for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# bash build_binary_single_op.sh {op_type} {soc_version} {output_path} {opc_info_csv}(optional)
SCRIPT_NAME_OF_GEN_OPCINFO="gen_opcinfo_for_socversion.sh"
COMMON_BINARY_CONCIG_NAME="binary_config.csv"
IMPL_FILE_NAME="all_ops_impl_mode.ini"

source get_threadnum_with_op.sh
source trans_soc_by_bash.sh
source build_env.sh

main() {
  echo "[INFO]excute file: $0"
  if [ $# -lt 4 ]; then
    echo "[ERROR]input error"
    echo "[ERROR]bash $0 {op_type} {soc_version} {output_path} {task_path} {opc_info_csv}(optional)"
    exit 1
  fi
  workdir=$(cd $(dirname $0); pwd)
  op_type=$1
  soc_version=$2
  soc_version_lower=${soc_version,,}
  output_path=$3
  task_path=$4
  opc_info_csv=""
  is_need_gen_opc_info=TRUE
  python_arg=${HI_PYTHON}
  if [ "${python_arg}" = "" ]; then
    python_arg="python3"
  fi
  if [ $# -gt 4 ]; then
    echo "[INFO]will get opcinfo from input arg"
    opc_info_csv=$5
    is_need_gen_opc_info=FALSE
  fi
  if [ "${is_need_gen_opc_info}" = "TRUE" ];then
    echo "[INFO]begin to gen opcinfo use ${SCRIPT_NAME_OF_GEN_OPCINFO}"
    opc_info_csv="${binary_temp_conf_dir}/_${soc_version_lower}_tmp.csv"
    if [ -e ${opc_info_csv} ]; then
      echo "[INFO]opcinfo exists: ${opc_info_csv}"
    else
      gen_file="${workdir}/${SCRIPT_NAME_OF_GEN_OPCINFO}"
      cmd="bash ${gen_file} ${soc_version} ${opc_info_csv}"
      ${cmd}
      echo "[INFO]end to gen opcinfo use ${SCRIPT_NAME_OF_GEN_OPCINFO}"
    fi
  fi

  # step0: gen task
  opc_task_cmd_file="${task_path}/${opc_task_name}"
  out_task_cmd_file="${task_path}/${out_task_name}"
  echo "[INFO]op:${op_type}: opc_task_cmd_file=${opc_task_cmd_file}"
  echo "[INFO]op:${op_type}: out_task_cmd_file=${out_task_cmd_file}"

  # step1: get op python file name from opc_info_csv
  cmd="sed -n "/^${op_type},/{p\;q\;}" ${opc_info_csv}"
  opc_info_list=$(${cmd})
  echo "[INFO]op:${op_type} get the opc info from ${opc_info_csv} is ${opc_info_list}"
  if [ "${opc_info_list}" == "" ];then
    echo "[WARNING]op:${op_type} do not get the opc info from ${opc_info_csv}, will ignore"
    exit 0
  fi
  op_python_file=`echo ${opc_info_list} | awk -F',' 'BEGIN{OFS=",";} { if (NR==1)print $2}' |tr -d '\\n' | tr -d '\\r'`
  # step2: get op function name from opc_info_csv
  op_func=`echo ${opc_info_list} | awk -F',' 'BEGIN{OFS=",";} { if (NR==1)print $3}' |tr -d '\\n' | tr -d '\\r'`
  # step3: get binary json name from config binary_config.csv or binary_config_{soc_version}.csv
  common_binary_config="${workdir}/../binary_config/${COMMON_BINARY_CONCIG_NAME}"
  cmd="sed -n "/^${op_type},/{p\;q\;}" ${common_binary_config}"
  opc_info_list=$(${cmd})
  binary_config_file=`echo ${opc_info_list} | awk -F',' 'BEGIN{OFS=",";} { if (NR==1)print $2}' |tr -d '\\n' | tr -d '\\r'`
  binary_config_file=`echo ${binary_config_file// /}`
  if [ "${binary_config_file}" == "" ];then
    echo "[WARNING]op:${op_type} do not get the binary config file, will ignore"
    exit 0
  fi
  echo "[INFO]op:${op_type} get the binary config file is ${binary_config_file}"

  # step 4: concat the full path and check
  op_python_full_path="${binary_param_dir}/${op_python_file}"  # generated dynamic python file path
  if ! test -f $op_python_full_path; then
    op_python_full_path="${ASCEND_OPP_PATH}/built-in/op_impl/ai_core/tbe/impl/${op_python_file}"
  fi
  # binary_config_full_path="${workdir}/../binary_config/${soc_version_lower}/${op_type}/${binary_config_file}"

  op_file_name=${op_python_full_path##*/}
  op_file_name_prefix=${op_file_name%.*}
  binary_config_full_path=$(get_binary_config_path ${workdir} ${soc_version_lower} ${op_type} ${op_file_name_prefix} ${binary_config_file})
  binary_compile_full_path="${output_path}/${soc_version_lower}/${op_file_name_prefix}/"
  binary_compile_json_full_path="${output_path}/config/${soc_version_lower}/${op_file_name_prefix}.json"
  binary_compile_json_path="${output_path}/config/${soc_version_lower}"
  echo "[INFO]op:${op_type} python full path is ${op_python_full_path}"
  echo "[INFO]op:${op_type} python func is ${op_func}"
  echo "[INFO]op:${op_type} binary config full path is ${binary_config_full_path}"
  echo "[INFO]op:${op_type} binary bin full path is ${binary_compile_full_path}"
  echo "[INFO]op:${op_type} binary json full path is ${binary_compile_json_full_path}"
  if [ ! -f "${binary_config_full_path}" ];then
    echo "[WARNING]op:${op_type} do not find the binary config file for ${binary_config_full_path}, will ignore"
    exit 0
  fi
  if [ ! -d "${binary_compile_full_path}" ];then
    echo "[INFO]op:${op_type} create binary bin path ${binary_compile_full_path}"
    mkdir -p ${binary_compile_full_path}
  fi
  if [ ! -d "${binary_compile_json_path}" ];then
    echo "[INFO]op:${op_type} create binary json path ${binary_compile_json_path}"
    mkdir -p ${binary_compile_json_path}
  fi

  # step 5: get simplified_key_mode from binary_simplified_key_mode.ini
  simplified_key_file=binary_simplified_key_mode.ini
  simplified_key_file=$(get_simplified_key_mode ${workdir} ${op_type} ${op_file_name_prefix} ${soc_version_lower} ${simplified_key_file})
  dos2unix $simplified_key_file
  path_of_ac_list="${workdir}/../binary_config/ascendc_config.json"
  key_word_in_list="\"name\":\s*\"${op_type}\""
  is_ac_operator=$(grep ${key_word_in_list} ${path_of_ac_list} | grep -w $soc_version_lower)
  key_mode_default=$(awk -F "=" '/\['${op_type}'\]/{flag=1;next}/\[/{flag=0} flag && /default/{print $2}' $simplified_key_file)
  key_mode_soc=$(awk -F "=" '/\['${op_type}'\]/{flag=1;next}/\[/{flag=0} flag && /\<'${soc_version_lower}'\>/{print $2}' $simplified_key_file)

  if [ "$key_mode_soc" != "" ]; then
      key_mode=${key_mode_soc}
      echo "mode 1"
  elif [ "$key_mode_default" != "" ]; then
      echo "mode 2"
      key_mode=${key_mode_default}
  else
      if [ "$is_ac_operator" != "" ]; then
          echo "mode 3"
          key_mode=0
      else
          echo "mode 4"
          key_mode="None"
      fi
  fi

  if [ "$key_mode" != "None" ]; then
      simplified_key_param="--simplified_key_mode=${key_mode}"
  else
      simplified_key_param=""
  fi

  # step 6: get impl_mode from all_ops_impl_mode.ini
  impl_mode_full_path="${workdir}/../binary_config/${IMPL_FILE_NAME}"
  impl_list=$(awk -F '=' '/^'${op_type}'=/{print $2;exit}' ${impl_mode_full_path})
  if [ "${impl_list}" = "" ]; then
    # 默认高性能模式
    impl_list="high_performance"
  fi

  # 获取 impl_mode 默认值
  file_implmode_default="${workdir}/../binary_config/binary_implmode_default.ini"
  dos2unix ${file_implmode_default}
  delimeter='='
  val=$(awk -F "$delimeter" '/\['${op_type}'\]/{a=1}a==1&&$1~/default/{print $2;exit}' $file_implmode_default)

  if [ -f "${binary_compile_json_full_path}" ];then
    echo "[WARNING]op:${op_type} will clean ${binary_compile_json_full_path}"
    rm -f {binary_compile_json_full_path}
  fi
  # step 7: do opc compile all kernel
  var_array=(${val//,/ })
  impl_list_array=(${impl_list//,/ })
  if [ ${#var_array[@]} -ge 2 ]; then
    unset impl_list_array
    impl_list_array=$val
  fi

  # 获取opc 入参的SOC version
  opc_soc_version=$(trans_soc ${soc_version})

  # 根据配置文件 确认某个算子kernel编译时拆分个数
  # get_thread_num ${op_type}

  # 所有算子的kernel  onebyone 进行编译
  get_thread_num_with_json_config ${binary_config_full_path}
  thread_num=$?
  echo "[INFO]op:${op_type} thread_num = ${thread_num}"
  opc_json_list=()
  for impl_mode in ${impl_list_array[@]}
  do
    impl_mode_name=$impl_mode
    if [ ${#var_array[@]} -ge 2 ]; then
      impl_mode_name="all"
    fi
    # gen new json file for impl_mode from ${binary_config_full_path}
    binary_config_new_path=${binary_config_full_path%/*}
    binary_config_name=${binary_config_full_path##*/}
    binary_config_name_prefix=${binary_config_name%.*}
    binary_config_new_full_path="${binary_config_new_path}/${binary_config_name_prefix}_${impl_mode_name}.json"
    ${python_arg} gen_opc_json_with_impl_mode.py ${binary_config_full_path} ${binary_config_new_full_path} ${impl_mode_name}
    ${python_arg} gen_opc_json_with_threadnum.py ${binary_config_new_full_path} ${thread_num}
    # get new file with thread

    for(( i=0;i<${thread_num};i=i+1)); do
    {
      new_file="${binary_config_new_full_path}_${i}"
      if [ "${val}" = "${impl_mode}" ];then
        impl_mode_default="${impl_mode},optional"
        cmd="opc ${op_python_full_path} --main_func=${op_func} --input_param=${new_file} --soc_version=${opc_soc_version} --output=${binary_compile_full_path} --impl_mode=${impl_mode_default} ${simplified_key_param} --op_mode=dynamic"
      else
        cmd="opc ${op_python_full_path} --main_func=${op_func} --input_param=${new_file} --soc_version=${opc_soc_version} --output=${binary_compile_full_path} --impl_mode=${impl_mode} ${simplified_key_param} --op_mode=dynamic"
      fi
      echo "[INFO]op:${op_type} do opc cmdis is ${cmd}"
      echo ${cmd} >> ${opc_task_cmd_file}
      cmd="${python_arg} gen_output_json.py ${new_file} ${binary_compile_full_path} ${binary_compile_json_full_path}"
      echo "[INFO]op:${op_type} gen compile json cmdis is ${cmd}"
      echo ${cmd} >> ${out_task_cmd_file}
    }
    done
  done
}
set -o pipefail
main "$@"|gawk '{print strftime("[%Y-%m-%d %H:%M:%S]"), $0}'
