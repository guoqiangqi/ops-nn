# Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
# This File is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
# Please refer to the Licence for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

cmake_minimum_required(VERSION 3.16)
set(PKG_NAME nn)
project(${PKG_NAME})

if(PROJECT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  message(STATUS "compile project with library")
  option(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG "Build ops-nn with cann pkg" ON)
else()
  message(STATUS "compile project with src")
  option(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG "Build ops-nn with cann source" OFF)
endif()

if(UNIX)
  set(SYSTEM_PREFIX ${CMAKE_SYSTEM_PROCESSOR}-linux)
endif()
set(OPS_NN_DIR ${CMAKE_CURRENT_SOURCE_DIR})

#外部传参
if(NOT ${CMAKE_BUILD_MODE} STREQUAL "FALSE")
  set(COMPILE_OP_MODE ${CMAKE_BUILD_MODE})
else()
  if(UT_TEST_ALL OR OP_HOST_UT)
    set(COMPILE_OP_MODE "-O0 -g")
  else()
    set(COMPILE_OP_MODE -O2)
  endif()
endif()

#Cmake Compile配置
set(CMAKE_CXX_STANDARD 17 CACHE STRING "c++17 is needed for this project")
include(cmake/dependencies.cmake)
include(cmake/third_party/nlohmann_json.cmake)
include(cmake/variables.cmake)
include(cmake/func.cmake)
include(cmake/opbuild.cmake)
include(cmake/intf_pub_linux.cmake)

if(UT_TEST_ALL OR OP_HOST_UT)
  # ut common dependencies
  include(cmake/intf_pub_llt_gccnative.cmake)
  include(cmake/ut.cmake)
  include(cmake/third_party/gtest.cmake)

  # op host ut
  if(UT_TEST_ALL OR OP_HOST_UT)
    set(OP_TILING_MODULE_NAME ${PKG_NAME}_op_tiling_ut)
    add_optiling_modules(${OP_TILING_MODULE_NAME})

    set(OP_INFERSHAPE_MODULE_NAME ${PKG_NAME}_op_infershape_ut)
    add_infershape_modules(${OP_INFERSHAPE_MODULE_NAME})
  endif()

  # op api ut
  if(UT_TEST_ALL OR OP_API_UT)
    set(OP_API_MODULE_NAME ${PKG_NAME}_op_api_ut)
  endif()

  # op graph ut
  if(UT_TEST_ALL OR OP_GRAPH_UT)
    set(OP_GRAPH_MODULE_NAME ${PKG_NAME}_op_graph_ut)
  endif()

  # op kernel ut
  if(UT_TEST_ALL OR OP_KERNEL_UT)
    set(OP_KERNEL_MODULE_NAME ${PKG_NAME}_op_kernel_ut)
  endif()

  add_subdirectory(tests/ut)
endif()

# 获取算子列表和算子目录列表
set(OP_LIST)
set(ALL_OP_LIST)
set(OP_DIR_LIST)
op_add_subdirectory(OP_LIST ALL_OP_LIST OP_DIR_LIST)
message(STATUS "OP LIST: ${OP_LIST}")
message(STATUS "ALL OP LIST: ${ALL_OP_LIST}")

if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
  add_subdirectory(inner)
endif()

foreach(op_category ${OP_CATEGORY_LIST})
  if (IS_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/${op_category})
    add_subdirectory(${op_category})
  endif()
endforeach()

# ophost shared
add_library(${OPHOST_NAME} SHARED
  $<$<TARGET_EXISTS:${OPHOST_NAME}_infer_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_infer_obj>>
  $<$<TARGET_EXISTS:${OPHOST_NAME}_tiling_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_tiling_obj>>
  $<$<TARGET_EXISTS:${OPHOST_NAME}_aicpu_objs>:$<TARGET_OBJECTS:${OPHOST_NAME}_aicpu_objs>>
)

if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
  add_dependencies(${OPHOST_NAME} optiling)
endif()

target_link_libraries(${OPHOST_NAME}
  PRIVATE
  c_sec
  -Wl,--no-as-needed
  register
  $<$<BOOL:${BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG}>:$<BUILD_INTERFACE:optiling>>
  $<$<TARGET_EXISTS:opsbase>:opsbase>
  -Wl,--as-needed
  exe_graph
  -Wl,--whole-archive
  tiling_api
  rt2_registry_static
  -Wl,--no-whole-archive
  $<$<TARGET_EXISTS:${OPHOST_NAME}_opapi_obj>:opbuild_gen_aclnn>
)

target_link_directories(${OPHOST_NAME}
  PRIVATE
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64
)

# opapi shared
add_library(${OPAPI_NAME} SHARED
  $<IF:$<TARGET_EXISTS:${OPHOST_NAME}_opapi_obj>,
    $<$<TARGET_EXISTS:${OPHOST_NAME}_opapi_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_opapi_obj>>,
    $<TARGET_PROPERTY:opbuild_gen_aclnn,SOURCES>>
)

if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
  add_dependencies(${OPHOST_NAME} opapi)
endif()

target_link_libraries(${OPAPI_NAME}
  PRIVATE
  c_sec
  nnopbase
  -Wl,--whole-archive
  $<$<TARGET_EXISTS:${OPHOST_NAME}_opapi_obj>:opbuild_gen_aclnn>
  -Wl,--no-whole-archive
  $<$<BOOL:${BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG}>:$<BUILD_INTERFACE:opapi>>
)

target_link_directories(${OPAPI_NAME}
  PRIVATE
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64
)

if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
  # opbuild
  set(op_host_srcs)
  set(op_classify_aclnn)
  set(op_classify_aclnn_inner)
  set(op_classify_aclnn_exclude)
  set(aclnn_types "aclnn" "aclnn_inner" "aclnn_exclude")

  foreach(aclnn_type ${aclnn_types})
    get_target_property(module_sources ${OPHOST_NAME}_opdef_${aclnn_type}_obj INTERFACE_SOURCES)
    if(module_sources)
      list(APPEND op_classify_${aclnn_type} ${module_sources})
      list(APPEND op_host_srcs ${module_sources})
    endif()
  endforeach()

  foreach(file ${op_classify_aclnn_inner})
      get_filename_component(name_with_ext ${file} NAME)
      string(REGEX REPLACE "_def.cpp" ".cpp" name_with_ext ${name_with_ext})
      list(FIND aclop_inner ${name_with_ext} INDEX)
      if (INDEX EQUAL -1)
          list(APPEND aclop_inner ${name_with_ext})
      else()
          message(STATUS "${file} exist in list aclop_inner")
      endif()
  endforeach()
  foreach(file ${op_classify_aclnn_exclude})
      get_filename_component(name_with_ext ${file} NAME)
      string(REGEX REPLACE "_def.cpp" ".cpp" name_with_ext ${name_with_ext})
      list(FIND aclop_exclude ${name_with_ext} INDEX)
      if (INDEX EQUAL -1)
          list(APPEND aclop_exclude ${name_with_ext})
      else()
          message(STATUS "${file} exist in list aclop_exclude")
      endif()
  endforeach()
  add_nn_target(opbuild_gen_aclnn "${op_host_srcs}" "${aclop_inner}" "${aclop_exclude}" aclop_headers)
  add_dependencies(${OPAPI_NAME} opbuild_gen_aclnn)
endif()

if(ENABLE_CUSTOM)
  # copy ascendc src for compile
  kernel_src_copy(TARGET ascendc_kernel_src_copy
    OP_LIST ${ALL_OP_LIST} # 当前未做算子间编译关联，先全拷贝
    IMPL_DIR ${OPS_NN_DIR}
    DST_DIR ${ASCEND_KERNEL_SRC_DST}
  )

  # binary compile
  foreach(compute_unit ${ASCEND_COMPUTE_UNIT})
    # generate aic-${compute_unit}-ops-info.json
    add_ops_info_target(TARGET ops_info_gen_${compute_unit}
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/tbe/op_info_cfg/ai_core/${compute_unit}/aic-${compute_unit}-ops-info.json
        OPS_INFO_DIR ${ASCEND_AUTOGEN_PATH}
        COMPUTE_UNIT ${compute_unit}
        INSTALL_DIR ${OPS_INFO_INSTALL_DIR}/${compute_unit}
    )

    # merge ops info ini files
    merge_ini_files(TARGET merge_ini_${compute_unit}
        OPS_INFO_DIR ${ASCEND_AUTOGEN_PATH}
        COMPUTE_UNIT ${compute_unit}
    )

    # generate ascendc impl py once
    if (NOT TARGET ascendc_impl_gen)
      add_ops_impl_target(TARGET ascendc_impl_gen
        OPS_INFO_DIR ${ASCEND_AUTOGEN_PATH}
        COMPUTE_UNIT ${compute_unit}
        IMPL_DIR ${CMAKE_CURRENT_SOURCE_DIR}
        OUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/tbe
        INSTALL_DIR ${IMPL_DYNAMIC_INSTALL_DIR}
      )
    endif()
    add_dependencies(ascendc_impl_gen opbuild_gen_aclnn ascendc_kernel_src_copy ops_info_gen_${compute_unit})

    foreach(op_name ${OP_LIST})
      # generate opc shell scripts for autogen binary config ops
      generate_bin_scripts(TARGET gen_bin_scripts
        OP_NAME ${op_name}
        OPS_INFO_DIR ${ASCEND_AUTOGEN_PATH}
        COMPUTE_UNIT ${compute_unit}
        OUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/binary/${compute_unit}
      )

      foreach(op_category ${OP_CATEGORY_LIST})
        set(binary_json ${CMAKE_CURRENT_SOURCE_DIR}/${op_category}/${op_name}/op_host/config/${compute_unit}/${op_name}_binary.json)
        if(EXISTS ${binary_json})
          # binary compile from binary json config
          message(STATUS "[INFO] On [${compute_unit}], [${op_name}] compile binary with self config.")
          compile_from_config(TARGET ascendc_bin_${compute_unit}_${op_name}
            OP_NAME ${op_name}
            BINARY_JSON ${binary_json}
            OPS_INFO_DIR ${ASCEND_AUTOGEN_PATH}
            IMPL_DIR ${CMAKE_CURRENT_SOURCE_DIR}/${op_category}/${op_name}/op_kernel
            CONFIG_DIR ${CMAKE_CURRENT_SOURCE_DIR}/${op_category}/${op_name}/op_host/config
            ADP_DIR ${CMAKE_CURRENT_BINARY_DIR}/tbe/dynamic
            OUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/binary/${compute_unit}
            INSTALL_DIR ${BIN_KERNEL_INSTALL_DIR}
            COMPUTE_UNIT ${compute_unit}
          )
          add_dependencies(ascendc_bin_${compute_unit}_${op_name} merge_ini_${compute_unit} ascendc_impl_gen)
        endif()
      endforeach()
    endforeach()

    # generate binary_info_config.json
    gen_binary_info_config_json(TARGET gen_bin_info_config_${compute_unit}
      BIN_DIR ${CMAKE_CURRENT_BINARY_DIR}/binary/${compute_unit}
      COMPUTE_UNIT ${compute_unit}
    )
    if(NOT TARGET gen_bin_info_config)
      add_custom_target(gen_bin_info_config)
    endif()
    add_dependencies(gen_bin_info_config gen_bin_info_config_${compute_unit})
  endforeach()

  #custom package library setting and install
  #op_api
  set_target_properties(${OPAPI_NAME} PROPERTIES OUTPUT_NAME "cust_opapi")

  install(TARGETS ${OPAPI_NAME}
    LIBRARY DESTINATION ${ACLNN_LIB_INSTALL_DIR}
  )
  # op_tiling
  add_library(cust_opmaster SHARED
    $<$<TARGET_EXISTS:${OPHOST_NAME}_tiling_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_tiling_obj>>
  )

  if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
    add_dependencies(cust_opmaster optiling)
  endif()

  target_link_libraries(cust_opmaster
    PRIVATE
    c_sec
    -Wl,--no-as-needed
    register
    $<$<BOOL:${BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG}>:$<BUILD_INTERFACE:optiling>>
    $<$<TARGET_EXISTS:opsbase>:opsbase>
    -Wl,--as-needed
    -Wl,--whole-archive
    tiling_api
    rt2_registry_static
    -Wl,--no-whole-archive
  )
  target_link_directories(cust_opmaster
    PRIVATE
    ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64
  )
  set_target_properties(cust_opmaster PROPERTIES OUTPUT_NAME "cust_opmaster_rt2.0")

  install(TARGETS cust_opmaster
    LIBRARY DESTINATION ${OPTILING_LIB_INSTALL_DIR}
  )
  add_custom_target(optiling_compat ALL
    COMMAND ln -sf lib/linux/${CMAKE_SYSTEM_PROCESSOR}/$<TARGET_FILE_NAME:cust_opmaster>
            ${CMAKE_CURRENT_BINARY_DIR}/liboptiling.so
  )
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/liboptiling.so
    DESTINATION ${OPTILING_INSTALL_DIR}
  )
  # op_proto
  add_library(cust_proto SHARED
    $<$<TARGET_EXISTS:${OPHOST_NAME}_infer_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_infer_obj>>
  )
  target_link_libraries(cust_proto
    PRIVATE
    c_sec
    -Wl,--no-as-needed
    register
    $<$<TARGET_EXISTS:opsbase>:opsbase>
    -Wl,--as-needed
    -Wl,--whole-archive
    rt2_registry_static
    -Wl,--no-whole-archive
  )
  target_link_directories(cust_proto
    PRIVATE
    ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64
  )
  set_target_properties(cust_proto PROPERTIES OUTPUT_NAME "cust_opsproto_rt2.0")

  install(TARGETS cust_proto
    LIBRARY DESTINATION ${OPPROTO_LIB_INSTALL_DIR}
  )
  file(GLOB_RECURSE proto_headers
    ${ASCEND_AUTOGEN_PATH}/*_proto.h
  )
  install(FILES ${proto_headers}
    DESTINATION ${OPPROTO_INC_INSTALL_DIR} OPTIONAL
  )
endif()

if(ENABLE_PACKAGE)
  # modify vendor_name in install.sh and upgrade.sh
  add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/scripts/install.sh ${CMAKE_BINARY_DIR}/scripts/upgrade.sh
    COMMAND mkdir -p ${CMAKE_BINARY_DIR}/scripts
    COMMAND cp -r ${CMAKE_SOURCE_DIR}/scripts/custom/* ${CMAKE_BINARY_DIR}/scripts/
    COMMAND sed -i "s/vendor_name=customize/vendor_name=${vendor_name}/g" ${CMAKE_BINARY_DIR}/scripts/*
  )
  add_custom_target(modify_vendor ALL DEPENDS ${CMAKE_BINARY_DIR}/scripts/install.sh ${CMAKE_BINARY_DIR}/scripts/upgrade.sh)
  install(DIRECTORY ${CMAKE_BINARY_DIR}/scripts/ DESTINATION . FILE_PERMISSIONS OWNER_EXECUTE OWNER_READ GROUP_READ)

  get_system_info(SYSTEM_INFO)

  # gen version.info
  add_custom_target(gen_version_info ALL
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/util/gen_version_info.sh ${ASCEND_CANN_PACKAGE_PATH} ${CMAKE_CURRENT_BINARY_DIR}
  )
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/version.info
    DESTINATION packages/vendors/${vendor_name}/)

  # CPack config
  set(CPACK_PACKAGE_NAME ${CMAKE_PROJECT_NAME})
  set(CPACK_PACKAGE_VERSION ${CMAKE_PROJECT_VERSION})
  set(CPACK_PACKAGE_DESCRIPTION "CPack ops nn project")
  set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "CPack ops nn project")
  set(CPACK_PACKAGE_DIRECTORY ${CMAKE_INSTALL_PREFIX})
  set(CPACK_PACKAGE_FILE_NAME "custom_ops_nn_${SYSTEM_INFO}.run")
  set(CPACK_GENERATOR External)
  set(CPACK_CMAKE_GENERATOR "Unix Makefiles")
  set(CPACK_EXTERNAL_ENABLE_STAGING TRUE)
  set(CPACK_EXTERNAL_PACKAGE_SCRIPT ${CMAKE_SOURCE_DIR}/cmake/makeself_custom.cmake)
  set(CPACK_EXTERNAL_BUILT_PACKAGES ${CPACK_PACKAGE_DIRECTORY}/_CPack_Packages/Linux/External/${CPACK_PACKAGE_FILE_NAME}/${CPACK_PACKAGE_FILE_NAME})
  include(CPack)
endif()

# packaging CANN-ops-nn-*.run
if(ENABLE_PACKAGING_RUN)
  # binary compile
  foreach(compute_unit ${ASCEND_COMPUTE_UNIT})
    # generate aic-${compute_unit}-ops-info.json
    add_ops_info_target(TARGET ops_info_gen_${compute_unit}
        OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/tbe/op_info_cfg/ai_core/${compute_unit}/aic-${compute_unit}-ops-info.json
        OPS_INFO_DIR ${ASCEND_AUTOGEN_PATH}
        COMPUTE_UNIT ${compute_unit}
        INSTALL_DIR ${OPS_INFO_INSTALL_DIR}/${compute_unit}
    )

    # merge ops info ini files
    merge_ini_files(TARGET merge_ini_${compute_unit}
        OPS_INFO_DIR ${ASCEND_AUTOGEN_PATH}
        COMPUTE_UNIT ${compute_unit}
    )

    # generate ascendc impl py once
    if (NOT TARGET ascendc_impl_gen)
      add_ops_impl_target(TARGET ascendc_impl_gen
        OPS_INFO_DIR ${ASCEND_AUTOGEN_PATH}
        COMPUTE_UNIT ${compute_unit}
        IMPL_DIR ${CMAKE_CURRENT_SOURCE_DIR}
        OUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/tbe
        INSTALL_DIR ${IMPL_DYNAMIC_INSTALL_DIR}
      )
    endif()
  endforeach()

  include(cmake/package.cmake)
endif()