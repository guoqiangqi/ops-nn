# Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
# This File is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
# Please refer to the Licence for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

# Ascend mode
if(DEFINED ENV{ASCEND_CUSTOM_PATH})
  set(ASCEND_DIR $ENV{ASCEND_CUSTOM_PATH})
else()
  if ("$ENV{USER}" STREQUAL "root")
    set(ASCEND_DIR /usr/local/Ascend/latest)
  else ()
    set(ASCEND_DIR $ENV{HOME}/Ascend/latest)
  endif()
endif()
message(STATUS "Search libs under install path ${ASCEND_DIR}")

if(UNIX)
  set(SYSTEM_PREFIX ${CMAKE_SYSTEM_PROCESSOR}-linux)
endif()

set(CMAKE_PREFIX_PATH ${ASCEND_DIR}/)
if(DEFINED ENV{ASCEND_CUSTOM_PATH})
  set(CMAKE_PREFIX_PATH
    ${ASCEND_DIR}/opensdk/opensdk/cmake
    ${ASCEND_DIR}/opensdk/opensdk/json
    ${ASCEND_DIR}/opensdk/opensdk/c_sec
    ${ASCEND_DIR}/opensdk/opensdk/gtest
    ${CMAKE_PREFIX_PATH})
endif()

set(CMAKE_MODULE_PATH
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/modules
  ${CMAKE_MODULE_PATH}
)
if(DEFINED ENV{ASCEND_CUSTOM_PATH})
  set(CMAKE_MODULE_PATH
    ${ASCEND_DIR}/opensdk/opensdk/cmake/modules
    ${CMAKE_MODULE_PATH}
  )
endif()
message(STATUS "CMAKE_MODULE_PATH            :${CMAKE_MODULE_PATH}")

set(OPS_NN_CXX_FLAGS)
string(APPEND OPS_NN_CXX_FLAGS " ${COMPILE_OP_MODE}")
string(APPEND OPS_NN_CXX_FLAGS " -Wall")
string(APPEND OPS_NN_CXX_FLAGS " -Wextra")
string(APPEND OPS_NN_CXX_FLAGS " -Wshadow")
string(APPEND OPS_NN_CXX_FLAGS " -Wformat=2")
string(APPEND OPS_NN_CXX_FLAGS " -fno-common")
string(APPEND OPS_NN_CXX_FLAGS " -fPIC")
if(NOT "${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
  # TODO: add -Werror when fix all compile warnings
  # string(APPEND OPS_NN_CXX_FLAGS " -Werror")
  string(APPEND OPS_NN_CXX_FLAGS " -Wformat-signedness")
endif()
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OPS_NN_CXX_FLAGS}")
message(STATUS "compile option:${CMAKE_CXX_FLAGS}")

if(DEFINED ENV{ASCEND_CUSTOM_PATH})
  set(ascend_protobuf_shared_ROOT ${ASCEND_DIR}/opensdk/opensdk/ascend_protobuf)
  find_package(ascend_protobuf_shared MODULE)
  find_package(alog MODULE REQUIRED)
  find_package(slog CONFIG REQUIRED)
  find_package(tiling_api CONFIG REQUIRED)
  find_package(mmpa CONFIG REQUIRED)
  find_package(platform CONFIG REQUIRED)
  find_package(nnopbase CONFIG REQUIRED)
endif()
find_package(securec MODULE)
find_package(json MODULE)
find_package(OPBASE)
find_package(metadef CONFIG)
if(NOT metadef_FOUND)
  find_package(metadef MODULE REQUIRED)
else()
  # metadef-config.cmake 提供
  if(metadef_INCLUDE_DIR)
    set(METADEF_INCLUDE_DIRS
        ${metadef_INCLUDE_DIR}/metadef
        ${metadef_INCLUDE_DIR}/metadef/external
        ${metadef_INCLUDE_DIR}/metadef/external/exe_graph
        ${metadef_INCLUDE_DIR}/metadef/external/graph
      )
    message(STATUS "found metadef include dir:  ${METADEF_INCLUDE_DIRS}")
  else()
    message(FATAL_ERROR "no metadef include found, please check compile environment")
  endif()
endif()

find_package(runtime CONFIG)
if(NOT runtime_FOUND)
  find_package(runtime MODULE REQUIRED)
else()
  # runtime-config.cmake 提供
  if(runtime_INCLUDE_DIR)
    set(NPURUNTIME_INCLUDE_DIRS
        ${runtime_INCLUDE_DIR}/ascendcl/external
        ${runtime_INCLUDE_DIR}/runtime
        ${runtime_INCLUDE_DIR}/nnopbase
        ${runtime_INCLUDE_DIR}/nnopbase/external
      )
    message(STATUS "found runtime include dir:  ${NPURUNTIME_INCLUDE_DIRS}")
  else()
    message(FATAL_ERROR "no runtime include found, please check compile environment")
  endif()
endif()
