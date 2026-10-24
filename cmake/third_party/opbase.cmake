# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
set(OPBASE_TAG_ID 0c5e25790f67e2c6f60c1df36d74d28f0e08ecfc)

# build.sh may construct its own CMake arguments; allow an explicit task-local environment override.
if((NOT DEFINED OPBASE_SOURCE_OVERRIDE OR OPBASE_SOURCE_OVERRIDE STREQUAL "") AND
   DEFINED ENV{OPBASE_SOURCE_OVERRIDE})
  set(OPBASE_SOURCE_OVERRIDE "$ENV{OPBASE_SOURCE_OVERRIDE}")
endif()

if(DEFINED OPBASE_SOURCE_OVERRIDE AND NOT OPBASE_SOURCE_OVERRIDE STREQUAL "")
  get_filename_component(OPBASE_SOURCE_PATH "${OPBASE_SOURCE_OVERRIDE}" REALPATH)
  if(NOT IS_DIRECTORY "${OPBASE_SOURCE_PATH}" OR
     NOT EXISTS "${OPBASE_SOURCE_PATH}/pkg_inc/op_common/atvoss/reduce/reduce_tiling_key_decl_deterministic.h")
    message(FATAL_ERROR "OPBASE_SOURCE_OVERRIDE must provide deterministic-level Reduce selectors")
  endif()
  message(STATUS "Use explicit opbase source: ${OPBASE_SOURCE_PATH}")
elseif(EXISTS "${PROJECT_SOURCE_DIR}/../../ops-base")
  get_filename_component(OPBASE_SOURCE_PATH
                         ${PROJECT_SOURCE_DIR}/../../ops-base REALPATH)
  message(STATUS "Find opbase source dir: ${OPBASE_SOURCE_PATH}")
elseif(EXISTS "${CANN_3RD_LIB_PATH}/opbase")
  get_filename_component(OPBASE_SOURCE_PATH
                         ${CANN_3RD_LIB_PATH}/opbase REALPATH)
  message(STATUS "Find opbase source dir: ${OPBASE_SOURCE_PATH}")
  execute_process(
    COMMAND git checkout ${OPBASE_TAG_ID}
    WORKING_DIRECTORY ${OPBASE_SOURCE_PATH}
    RESULT_VARIABLE EXEC_RESULT
    OUTPUT_VARIABLE EXEC_INFO
    ERROR_VARIABLE EXEC_ERROR
  )
  if(${EXEC_RESULT})
    message(FATAL_ERROR "Git checkout failed! error: ${EXEC_ERROR}")
  endif()
else()
  if(EXISTS "${PROJECT_SOURCE_DIR}/build/_deps/opbase-subbuild")
    file(REMOVE_RECURSE ${PROJECT_SOURCE_DIR}/build/_deps/opbase-subbuild)
  endif()
  include(FetchContent)

  FetchContent_Declare(
    opbase
    GIT_REPOSITORY https://gitcode.com/cann/opbase.git
    GIT_TAG ${OPBASE_TAG_ID}
    GIT_PROGRESS TRUE
    SOURCE_DIR ${CANN_3RD_LIB_PATH}/opbase)

  FetchContent_Populate(opbase)

  set(OPBASE_SOURCE_PATH ${CANN_3RD_LIB_PATH}/opbase)

  if(EXISTS ${OPBASE_SOURCE_PATH}/aicpu_common)
    file(REMOVE_RECURSE ${OPBASE_SOURCE_PATH}/aicpu_common)
  endif()
  if(EXISTS ${OPBASE_SOURCE_PATH}/pkg_inc/op_common/log)
    file(REMOVE_RECURSE ${OPBASE_SOURCE_PATH}/pkg_inc/op_common/log)
  endif()
  if(EXISTS ${OPBASE_SOURCE_PATH}/pkg_inc/op_common/op_host)
    file(REMOVE_RECURSE ${OPBASE_SOURCE_PATH}/pkg_inc/op_common/op_host)
  endif()
  if(EXISTS ${OPBASE_SOURCE_PATH}/pkg_inc/op_common/op_kernel)
    file(REMOVE_RECURSE ${OPBASE_SOURCE_PATH}/pkg_inc/op_common/op_kernel)
  endif()
endif()
