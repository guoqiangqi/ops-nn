# Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
# This File is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
# Please refer to the Licence for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

if(OPBASE_FOUND)
  message(STATUS "OpBase has been found")
  return()
endif()

include(FindPackageHandleStandardArgs)

set(OPBASE_SEARCH_PATH
  ${ASCEND_DIR}/${SYSTEM_PREFIX}/include
  ${TOP_DIR}/ops-base/include             # compile with ci
  ${CANN_ROOT}/../../../ops-base/include  # compile with cann
  ${OPS_NN_DIR}/../../ops-base/include    # compile with current build.sh
)

set(OPBASE_LIB_SEARCH_PATH ${ASCEND_DIR}/${SYSTEM_PREFIX})

find_path(OPBASE_INC_DIR NAMES op_common/op_host/util/opbase_export.h PATHS ${OPBASE_SEARCH_PATH})

find_library(OPBASE_LIB_DIR NAME ops_base PATHS ${OPBASE_LIB_SEARCH_PATH} PATH_SUFFIXES lib64)

find_package_handle_standard_args(OPBASE
            REQUIRED_VARS OPBASE_INC_DIR)

if(OPBASE_LIB_DIR)
  add_library(opsbase SHARED IMPORTED)
  set_target_properties(opsbase PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES ${OPBASE_INC_DIR}
    IMPORTED_LOCATION ${OPBASE_LIB_DIR}
  )
endif()

if(OPBASE_FOUND)
  if(NOT OPBASE_FIND_QUIETLY)
    message(STATUS "Find OPABSE include:${OPBASE_INC_DIR}")
    message(STATUS "Find OPABSE lib:${OPBASE_LIB_DIR}")
    if(OPBASE_INC_DIR)
      set(OPBASE_INC_DIRS
        ${OPBASE_INC_DIR}
        ${OPBASE_INC_DIR}/op_common
        ${OPBASE_INC_DIR}/op_common/op_host
        ${OPBASE_INC_DIR}/op_common/atvoss
      )
    endif()
  endif()
endif()