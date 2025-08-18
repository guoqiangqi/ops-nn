# Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
# This File is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
# Please refer to the Licence for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

function (add_nngen_target target prefix gen_option in_srcs out_srcs out_headers out_dir extra_dir)
  if(NOT in_srcs)
    message(STATUS "No in_srcs, skip ${target}")
    return()
  endif()

  add_library(gen_op_host_${prefix} SHARED ${in_srcs})
  target_link_libraries(gen_op_host_${prefix} PRIVATE
                        $<BUILD_INTERFACE:intf_pub>
                        exe_graph
                        register
                        c_sec
  )
  target_compile_options(gen_op_host_${prefix} PRIVATE
    -fno-common
  )

  add_custom_command(OUTPUT ${out_srcs} ${out_headers}
                     COMMAND OPS_PROTO_SEPARATE=1
                             OPS_PROJECT_NAME=${prefix}
                             OPS_ACLNN_GEN=${gen_option}
                             OPS_PRODUCT_NAME=\"${ASCEND_COMPUTE_UNIT}\"
                             ${OP_BUILD_TOOL}
                             $<TARGET_FILE:gen_op_host_${prefix}>
                             ${out_dir}/${extra_dir}
  )

  add_custom_target(${target}
                    DEPENDS ${out_srcs} ${out_headers}
  )
  add_dependencies(${target} gen_op_host_${prefix})
  if(TARGET op_build)
      add_dependencies(${target} op_build)
  endif()
endfunction()

function (add_nn_target target all_srcs aclnn_inner_srcs aclnn_exclude_srcs aclnn_out_headers)
  set(aclnn_default_in_srcs)
  set(aclnn_default_out_srcs)
  set(aclnn_default_out_headers)
  set(aclnn_inner_in_srcs)
  set(aclnn_inner_out_srcs)
  set(aclnn_inner_out_headers)
  set(aclnn_exclude_in_srcs)
  set(aclnn_exclude_in_headers)
  file(MAKE_DIRECTORY ${ASCEND_AUTOGEN_PATH}/inner)
  file(MAKE_DIRECTORY ${ASCEND_AUTOGEN_PATH}/exc)
  foreach(src ${all_srcs})
    get_filename_component(name_without_ext ${src} NAME_WE)
    get_filename_component(name_with_ext ${src} NAME)
    string(REGEX REPLACE "_def$" "" _op_name ${name_without_ext})
    string(REGEX REPLACE "_def.cpp" ".cpp" name_with_ext ${name_with_ext})
    set(exclude_match FALSE)
    set(inner_match FALSE)
    foreach(exc ${aclnn_exclude_srcs})
      if("${exc}x" STREQUAL "${name_with_ext}x")
        set(exclude_match TRUE)
        break()
      endif()
    endforeach()
    if(${exclude_match})
      message(STATUS "${src} NO_NEED generate aclnn interface.")
      list(APPEND aclnn_exclude_in_srcs ${src})
      list(APPEND aclnn_exclude_out_srcs ${ASCEND_AUTOGEN_PATH}/exc/aclnn_${_op_name}.cpp)
      list(APPEND aclnn_exclude_out_headers ${ASCEND_AUTOGEN_PATH}/exc/aclnn_${_op_name}.h)
      get_filename_component(${_op_name}_OP_HOST_DIR ${src} DIRECTORY)
      # list(APPEND aclnn_exclude_in_headers ${${_op_name}_OP_HOST_DIR}/op_api/aclnn_${_op_name}.h)
      file(GLOB ${_op_name}_op_api_header ${${_op_name}_OP_HOST_DIR}/op_api/aclnn_*.h)
      list(APPEND aclnn_exclude_in_headers ${${_op_name}_op_api_header})
      continue()
    endif()
    foreach(inner ${aclnn_inner_srcs})
      if("${inner}x" STREQUAL "${name_with_ext}x")
        set(inner_match TRUE)
        break()
      endif()
    endforeach()
    if(${inner_match})
      message(STATUS "${src}  generate aclnnInner interface.")
      list(APPEND aclnn_inner_in_srcs ${src})
      list(APPEND aclnn_inner_out_srcs ${ASCEND_AUTOGEN_PATH}/inner/aclnnInner_${_op_name}.cpp)
      list(APPEND aclnn_inner_out_headers ${ASCEND_AUTOGEN_PATH}/inner/aclnnInner_${_op_name}.h)
    else()
      message(STATUS "${src}  generate aclnn interface.")
      list(APPEND aclnn_default_in_srcs ${src})
      list(APPEND aclnn_default_out_srcs ${ASCEND_AUTOGEN_PATH}/aclnn_${_op_name}.cpp)
      list(APPEND aclnn_default_out_headers ${ASCEND_AUTOGEN_PATH}/aclnn_${_op_name}.h)
      foreach(extra_version_op ${aclnn_extra_version})
        string(FIND ${extra_version_op} ${_op_name} RESULT)
        if(NOT ${RESULT} EQUAL -1)
          list(APPEND aclnn_default_out_srcs ${ASCEND_AUTOGEN_PATH}/aclnn_${extra_version_op}.cpp)
          list(APPEND aclnn_default_out_headers ${ASCEND_AUTOGEN_PATH}/aclnn_${extra_version_op}.h)
          break()
        endif()
      endforeach()
    endif()
  endforeach()

  add_nngen_target(opbuild_gen_aclnn_default aclnn 1 "${aclnn_default_in_srcs}" "${aclnn_default_out_srcs}" "${aclnn_default_out_headers}"
                   ${ASCEND_AUTOGEN_PATH} "")
  add_nngen_target(opbuild_gen_aclnn_inner aclnnInner 1 "${aclnn_inner_in_srcs}" "${aclnn_inner_out_srcs}" "${aclnn_inner_out_headers}"
                   ${ASCEND_AUTOGEN_PATH} inner)
  add_nngen_target(opbuild_gen_aclnn_exc aclnnExc 0 "${aclnn_exclude_in_srcs}" "${aclnn_exclude_out_srcs}" "${aclnn_exclude_out_headers}"
                   ${ASCEND_AUTOGEN_PATH} exc)
  add_custom_target(opbuild_gen_aclnn_all)

  set(dependency_list)
  if(TARGET opbuild_gen_aclnn_default)
    list(APPEND dependency_list opbuild_gen_aclnn_default)
  endif()
  if(TARGET opbuild_gen_aclnn_inner)
    list(APPEND dependency_list opbuild_gen_aclnn_inner)
  endif()
  if(TARGET opbuild_gen_aclnn_exc)
    list(APPEND dependency_list opbuild_gen_aclnn_exc)
  endif()
  if(dependency_list)
    add_dependencies(opbuild_gen_aclnn_all ${dependency_list})
  endif()

  if(TARGET opbuild_gen_aclnn_default OR TARGET opbuild_gen_aclnn_inner)
    set_source_files_properties(${aclnn_default_out_srcs} ${aclnn_inner_out_srcs} PROPERTIES GENERATED TRUE)
    add_library(${target} STATIC ${aclnn_default_out_srcs} ${aclnn_inner_out_srcs})
    add_dependencies(${target} opbuild_gen_aclnn_all)
  elseif(TARGET opbuild_gen_aclnn_exc)
    add_library(${target} STATIC ${aclnn_exclude_in_srcs})
    add_dependencies(${target} opbuild_gen_aclnn_all)
  else()
    message(FATAL_ERROR "No opbuild target generated.")
  endif()
  target_include_directories(${target}
    PRIVATE
    ${ASCEND_DIR}/include
  )
  
  set(${aclnn_out_headers} ${aclnn_default_out_headers} PARENT_SCOPE)

  if(ENABLE_PACKAGE)
    install(FILES ${aclnn_default_out_headers}
            DESTINATION ${ACLNN_INC_INSTALL_DIR} OPTIONAL)
    install(FILES ${aclnn_inner_out_headers}
            DESTINATION ${ACLNN_INC_INSTALL_DIR} OPTIONAL)
    install(FILES ${aclnn_exclude_in_headers}
            DESTINATION ${ACLNN_INC_INSTALL_DIR} OPTIONAL)
  endif()
endfunction()
