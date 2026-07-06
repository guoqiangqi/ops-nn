# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# Findopbase_libs.cmake — 查找预编译的 opbase 静态库（opbase_infer_static / opbase_tiling_static / opbase_util_static）
#
# 该模块被 add_opbase_modules() 调用（find_package(opbase_libs MODULE QUIET)），
# 当预编译库可用时将创建 STATIC IMPORTED 目标供包装为 INTERFACE 库。
#
# 定义的目标:
#   opbase_infer_static   — 预编译的 opbase infer 静态库
#   opbase_tiling_static  — 预编译的 opbase tiling 静态库
#   opbase_util_static    — 预编译的 opbase util 静态库
#
# 输出变量:
#   opbase_libs_FOUND     — 所有三个静态库均找到时为 TRUE

if(TARGET opbase_infer_static AND TARGET opbase_tiling_static AND TARGET opbase_util_static)
  return()
endif()

include(FindPackageHandleStandardArgs)

set(OPBASE_LIBS_SEARCH_PATHS
  ${OPBASE_SOURCE_PATH}/build/lib
  ${OPBASE_SOURCE_PATH}/lib
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64
)

find_library(OPBASE_INFER_STATIC_LIB
  NAMES libopbase_infer_static.a opbase_infer_static
  PATHS ${OPBASE_LIBS_SEARCH_PATHS}
  NO_CMAKE_SYSTEM_PATH
  NO_CMAKE_FIND_ROOT_PATH
)

find_library(OPBASE_TILING_STATIC_LIB
  NAMES libopbase_tiling_static.a opbase_tiling_static
  PATHS ${OPBASE_LIBS_SEARCH_PATHS}
  NO_CMAKE_SYSTEM_PATH
  NO_CMAKE_FIND_ROOT_PATH
)

find_library(OPBASE_UTIL_STATIC_LIB
  NAMES libopbase_util_static.a opbase_util_static
  PATHS ${OPBASE_LIBS_SEARCH_PATHS}
  NO_CMAKE_SYSTEM_PATH
  NO_CMAKE_FIND_ROOT_PATH
)

find_package_handle_standard_args(opbase_libs
  REQUIRED_VARS
    OPBASE_INFER_STATIC_LIB
    OPBASE_TILING_STATIC_LIB
    OPBASE_UTIL_STATIC_LIB
)

if(opbase_libs_FOUND)
  if(NOT TARGET opbase_infer_static)
    add_library(opbase_infer_static STATIC IMPORTED)
    set_target_properties(opbase_infer_static PROPERTIES
      IMPORTED_LOCATION ${OPBASE_INFER_STATIC_LIB}
    )
  endif()
  if(NOT TARGET opbase_tiling_static)
    add_library(opbase_tiling_static STATIC IMPORTED)
    set_target_properties(opbase_tiling_static PROPERTIES
      IMPORTED_LOCATION ${OPBASE_TILING_STATIC_LIB}
    )
  endif()
  if(NOT TARGET opbase_util_static)
    add_library(opbase_util_static STATIC IMPORTED)
    set_target_properties(opbase_util_static PROPERTIES
      IMPORTED_LOCATION ${OPBASE_UTIL_STATIC_LIB}
    )
  endif()
  message(STATUS "Found opbase static libs: ${OPBASE_INFER_STATIC_LIB}, ${OPBASE_TILING_STATIC_LIB}, ${OPBASE_UTIL_STATIC_LIB}")
endif()
