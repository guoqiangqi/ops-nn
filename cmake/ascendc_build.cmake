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

  if(ENABLE_JIT)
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
      # 算子切换到使用asc的能力做kernel编译，此时才会在op_kernel下有CMakeLists.txt
      if(NOT EXISTS ${OP_DIR}/op_kernel/CMakeLists.txt)
        list(FIND self_build_op_list ${OP_DIR} INDEX)
        if(INDEX EQUAL -1)
            list(APPEND self_build_op_list "${OP_DIR}")  # 考虑可能的重复
        endif()
        continue()
      endif()

      get_filename_component(op_name ${OP_DIR} NAME)
        set(binary_json ${OP_DIR}/op_host/config/${compute_unit}/${op_name}_binary.json)
        if(EXISTS ${binary_json})
            list(FIND ASCEND_OP_NAME ${op_name} INDEX)
            if(NOT "${ASCEND_OP_NAME}" STREQUAL "" AND INDEX EQUAL -1)
                continue()
            endif()
            file(GLOB op_def "${OP_DIR}/op_host/${op_name}_mdc_def.cpp" "${OP_DIR}/op_host/${op_name}_def.cpp")
            list(APPEND op_def_list "${op_def}")
        endif()
    endforeach()

    if(op_def_list)
      # TODO: 需要考虑跟打包逻辑联动：考虑部分asc编译、全部asc编译、不走asc编译三种情况，并考虑自定义算子包和builtin包两种情况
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

      # TODO: 这里做系统级的配置：编译选项：头文件搜索路径、common代码依赖 oom等
      npu_op_kernel_options(ascendc_kernels_lib ALL OPTIONS -I\${ASCEND_HOME_PATH}/pkg_inc/op_common)
    endif()
  endforeach()

  set(SELF_COMPILED_OP_DIRS ${self_build_op_list} CACHE STRING "Self Compiled Ops Dirs" FORCE)
endfunction()