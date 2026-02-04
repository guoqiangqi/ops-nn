# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

###################################################################################################
# try to build with ascendc framkwork
###################################################################################################
function(build_with_asc)
  if(PREPROCESS_ONLY)
    return()
  endif()

  set(tiling_lib ${OPHOST_NAME}_tiling_obj)
  if(ENABLE_CUSTOM)
    set(tiling_lib cust_opmaster)
  endif()

  unset(self_build_op_list)
  foreach(compute_unit ${ASCEND_COMPUTE_UNIT})
    unset(op_def_list)
    foreach(OP_DIR ${COMPILED_OP_DIRS})
      get_filename_component(op_name ${OP_DIR} NAME)
      list(FIND ASCEND_OP_NAME ${op_name} INDEX)
      if(NOT "${ASCEND_OP_NAME}" STREQUAL "" AND INDEX EQUAL -1)
        continue()
      endif()

      check_switch_to_asc_build(${OP_DIR})
      if(support_asc_build)
        file(GLOB op_defs "${OP_DIR}/op_host/${op_name}_mdc_def.cpp" "${OP_DIR}/op_host/${op_name}_def.cpp")
        check_support_soc(${OP_DIR} ${op_name} ${compute_unit} ${op_defs})
        if(support_soc)
          list(APPEND op_def_list "${op_defs}")
          continue()
        endif()
      endif()

      list(FIND self_build_op_list ${OP_DIR} INDEX)
      if(INDEX EQUAL -1)
          list(APPEND self_build_op_list "${OP_DIR}")  # 考虑可能的重复
      endif()
    endforeach()

    if(op_def_list)
      npu_op_code_gen(
        SRC ${op_def_list}
        PACKAGE ${ASC_OP_PKG_NAME}
        COMPILE_OPTIONS -g
        OUT_DIR ${ASCEND_AUTOGEN_PATH}
        OPTIONS OPS_PRODUCT_NAME "aclnnExc"
                OPS_PROJECT_NAME ${compute_unit}
                OPS_ACLNN_GEN 0
      )

      npu_op_kernel_library(ascendc_kernels_lib
        SRC_BASE ${ASCEND_KERNEL_SRC_DST}
        TILING_LIBRARY ${tiling_lib})

      if(${CMAKE_BUILD_TYPE} STREQUAL "Debug")
        set(option_build_type "--op_debug_config=debug")
      endif()
      if(ENABLE_OOM)
        set(option_oom "--op_debug_config=oom")
      endif()
      if(ENABLE_DUMP_CCE)
        set(option_dump_cce "--op_debug_config=dump_cce")
      endif()
      npu_op_kernel_options(ascendc_kernels_lib ALL
        OPTIONS
          -I\${ASCEND_HOME_PATH}/pkg_inc/op_common
          -I${BUILD_PATH}/tbe/ascendc/common  # TODO: 规避asc的编译临时目录结构和安装结构不一样的问题，上库时删除
          ${option_build_type} ${option_oom} ${option_dump_cce}
      )
    endif()
  endforeach()

  set(SELF_COMPILED_OP_DIRS ${self_build_op_list} CACHE STRING "Self Compiled Ops Dirs" FORCE)
endfunction()

###################################################################################################
# check op whether support asc build
###################################################################################################
function(check_switch_to_asc_build op_dir)
  # 算子切换到使用asc的能力做kernel编译，此时才会在op_kernel下有CMakeLists.txt
  if(EXISTS ${op_dir}/op_kernel/CMakeLists.txt)
    set(support_asc_build True PARENT_SCOPE)
    return()
  endif()

  file(READ ${op_dir}/CMakeLists.txt content)
  # 算子根目录下CMakeLists.txt里有add_kernel_sources调用认为切了asc编译工程
  string(REGEX MATCH "add_kernel_sources" switch_to_asc "${content}")
  if(switch_to_asc)
    set(support_asc_build True PARENT_SCOPE)
    return()
  endif()

  set(support_asc_build False PARENT_SCOPE)
endfunction()


###################################################################################################
# check whether op support specified soc
###################################################################################################
function(check_support_soc op_dir op_name compute_unit op_defs)
  set(binary_json ${op_dir}/op_host/config/${compute_unit}/${op_name}_binary.json)
  if(EXISTS ${binary_json})
    set(support_soc True PARENT_SCOPE)
    return()
  endif()

  foreach(op_def ${op_defs})
    file(READ ${op_def} content)
    if("${content}" MATCHES "AddConfig\\(\\\"${compute_unit}\\\"")
     set(support_soc True PARENT_SCOPE)
      return()
    endif()
  endforeach()

  set(support_soc False PARENT_SCOPE)
endfunction()