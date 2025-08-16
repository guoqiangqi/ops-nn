# Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
# This File is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
# Please refer to the Licence for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

include(FindPackageHandleStandardArgs)
set(runtime_FOUND ON)
#search acl.h
set(ACL_SEARCH_PATH
  ${TOP_DIR}/ace/npuruntime/acl/inc/external            # compile with ci
  ${CANN_ROOT}/../../../ace/npuruntime/acl/inc/external # compile with cann
  ${OPS_NN_DIR}../../ace/npuruntime/acl/inc/external  # compile with current build.sh
)
find_path(ACL_INC_DIR NAMES acl/acl.h
      PATHS ${ACL_SEARCH_PATH}
)
if(NOT ACL_INC_DIR)
  set(runtime_FOUND OFF)
  message(FATAL_ERROR "no source acl include dir found")
endif()
message(STATUS "found source acl include dir:  ${ACL_INC_DIR}")

#search rt.h
set(RUNTIME_SEARCH_PATH
  ${TOP_DIR}/ace/npuruntime/            # compile with ci
  ${CANN_ROOT}/../../../ace/npuruntime  # compile with cann
  ${OPS_NN_DIR}/../../ace/npuruntime  # compile with current build.sh
)
find_path(RUNTIME_INC_DIR NAMES inc/runtime/rt.h
      PATHS ${RUNTIME_SEARCH_PATH})
if(NOT RUNTIME_INC_DIR)
  set(runtime_FOUND OFF)
  message(FATAL_ERROR "no source runtime include dir found")
endif()
message(STATUS "found source runtime include dir:  ${RUNTIME_INC_DIR}")

if(runtime_FOUND)
  if(NOT runtime_FIND_QUIETLY)
    string(REGEX REPLACE "/inc$" "" RUNTIME_INC_DIR ${RUNTIME_INC_DIR})  # 临时规避：CI环境多一级子目录，要去掉
    set(NPURUNTIME_INCLUDE_DIRS
      ${ACL_INC_DIR}/
      ${RUNTIME_INC_DIR}/inc
      ${RUNTIME_INC_DIR}/inc/runtime
      ${RUNTIME_INC_DIR}/inc/external
      ${RUNTIME_INC_DIR}/inc/nnopbase
    )
    message(STATUS "found source npuruntime include dir:  ${NPURUNTIME_INCLUDE_DIRS}")
  endif()
endif()