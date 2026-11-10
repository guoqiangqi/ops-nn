# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# Ascend mode
if(DEFINED ENV{ASCEND_HOME_PATH})
  set(ASCEND_DIR $ENV{ASCEND_HOME_PATH})
else()
  if ("$ENV{USER}" STREQUAL "root")
    if(EXISTS /usr/local/Ascend/ascend-toolkit/latest)
      set(ASCEND_DIR /usr/local/Ascend/ascend-toolkit/latest)
    else()
      set(ASCEND_DIR /usr/local/Ascend/cann)
    endif()
  else()
    if(EXISTS $ENV{HOME}/Ascend/ascend-toolkit/latest)
      set(ASCEND_DIR $ENV{HOME}/Ascend/ascend-toolkit/latest)
    else()
      set(ASCEND_DIR $ENV{HOME}/Ascend/latest)
    endif()
  endif()
endif()
set(ASCEND_CANN_PACKAGE_PATH ${ASCEND_DIR})
message(STATUS "Search libs under install path ${ASCEND_DIR}")

set(CMAKE_PREFIX_PATH ${ASCEND_DIR}/)

set(CMAKE_MODULE_PATH
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/modules
  ${CMAKE_MODULE_PATH}
)
message(STATUS "CMAKE_MODULE_PATH            :${CMAKE_MODULE_PATH}")

set(OPS_NN_CXX_FLAGS)
string(APPEND OPS_NN_CXX_FLAGS " ${COMPILE_OP_MODE}")
string(APPEND OPS_NN_CXX_FLAGS " -Wall")
string(APPEND OPS_NN_CXX_FLAGS " -Wextra")
string(APPEND OPS_NN_CXX_FLAGS " -Wshadow")
string(APPEND OPS_NN_CXX_FLAGS " -Wformat=2")
string(APPEND OPS_NN_CXX_FLAGS " -fno-common")
string(APPEND OPS_NN_CXX_FLAGS " -fPIC")
string(APPEND OPS_NN_CXX_FLAGS " -Wno-error=deprecated-declarations")
if(NOT "${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
  if(ENABLE_ASAN)
    string(APPEND OPS_NN_CXX_FLAGS " -Wno-error")
  # TODO: add -Werror when fix all compile warnings
  # else()
  #   string(APPEND OPS_NN_CXX_FLAGS " -Werror")
  endif()
  string(APPEND OPS_NN_CXX_FLAGS " -Wformat-signedness")
endif()
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OPS_NN_CXX_FLAGS}")
message(STATUS "compile option:${CMAKE_CXX_FLAGS}")

if(NOT DEFINED TOP_DIR)
  get_filename_component(_ops_pkg_top_dir "${CMAKE_CURRENT_SOURCE_DIR}/../.." REALPATH )
  if(EXISTS "${_ops_pkg_top_dir}/metadef" OR EXISTS "${_ops_pkg_top_dir}/ops-base")
    set(TOP_DIR "${_ops_pkg_top_dir}")
    message(STATUS "TOP_DIR is set to ${TOP_DIR}")
  endif()
endif()

if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
  if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/${SYSTEM_PREFIX}/tikcpp/ascendc_kernel_cmake")
    find_package(ASC REQUIRED HINTS ${ASCEND_CANN_PACKAGE_PATH}/${SYSTEM_PREFIX}/tikcpp/ascendc_kernel_cmake)
    list(APPEND CMAKE_MODULE_PATH ${ASCEND_CANN_PACKAGE_PATH}/include/ge/cmake)
    if(NOT ENABLE_OP_KERNEL)
      find_package(GenerateEsPackage MODULE QUIET)
      if(NOT GenerateEsPackage_FOUND)
        message("")
        message("================================================================")
        message(" GenerateEsPackage package not found!")
        message("================================================================")
        message("Refer to the \"Operator Invocation\" chapter (environment preparation section) in the README and update the toolkit package to the latest version.")
        message("")
        message(FATAL_ERROR "Build terminated: Missing required dependency package GenerateEsPackage.")
      endif()
    endif()
  else()
    find_package(ASC REQUIRED HINTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
  endif()
endif()
find_package(dlog MODULE REQUIRED)
find_package(securec MODULE)
find_package(OPBASE MODULE REQUIRED)
find_package(platform MODULE REQUIRED)
find_package(metadef MODULE REQUIRED)

if(ENABLE_OP_KERNEL)
  list(APPEND METADEF_INCLUDE_DIRS
  ${TOP_DIR}/metadef/inc
  ${TOP_DIR}/metadef/inc/external/asc
  ${TOP_DIR}/air/inc/graph_metadef/external
  )
endif()
if(ENABLE_OP_KERNEL AND NOT TARGET rt2_registry_static)
  foreach(_metadef_lib exe_graph register app_registry rt2_registry rt2_registry_static)
    if(NOT TARGET ${_metadef_lib})
      add_library(${_metadef_lib} INTERFACE)
    endif()
  endforeach()
endif()

find_package(mmpa MODULE REQUIRED)
find_package(runtime MODULE REQUIRED)
find_package(nnopbase MODULE REQUIRED)
find_package(tilingapi MODULE REQUIRED)
find_package(aicpu MODULE REQUIRED)
if(ENABLE_TEST)
  list(APPEND CMAKE_PREFIX_PATH ${ASCEND_DIR}/tools/tikicpulib/lib/cmake)
  find_package(tikicpulib REQUIRED)
endif()
