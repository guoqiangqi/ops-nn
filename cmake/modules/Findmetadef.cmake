# Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
# This File is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
# Please refer to the Licence for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

include(FindPackageHandleStandardArgs)

set(METADEF_SEARCH_PATH
  ${TOP_DIR}/metadef/inc             # compile with ci
  ${CANN_ROOT}/../../../metadef/inc/ # compile with cann
  ${OPS_NN_DIR}/../../metadef/inc/   # compile with current build.sh
)

find_path(METADEF_INC_DIR NAMES external/register/op_def.h external/register/register.h
      PATHS ${METADEF_SEARCH_PATH})

message(STATUS "find path METADEF_INC_DIR is ${METADEF_INC_DIR}")

find_package_handle_standard_args(metadef
      REQUIRED_VARS METADEF_INC_DIR)

if(metadef_FOUND)
  if(NOT metadef_FIND_QUIETLY)
    string(REGEX REPLACE "/external$" "" METADEF_INC_DIR ${METADEF_INC_DIR})  # 临时规避：CI环境多一级子目录，要去掉
    set(METADEF_INCLUDE_DIRS
      ${METADEF_INC_DIR}/
      ${METADEF_INC_DIR}/external
      ${METADEF_INC_DIR}/external/exe_graph
      ${METADEF_INC_DIR}/external/graph
      ${METADEF_INC_DIR}/../third_party/transformer/inc
    )
    message(STATUS "found source metadef include dir:  ${METADEF_INCLUDE_DIRS}")
  endif()
endif()