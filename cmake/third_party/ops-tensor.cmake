# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
set(OPTENSOR_TAG_ID 34059053d9f48e9c74aa7457c35107de8c71f56a)

if(EXISTS "${PROJECT_SOURCE_DIR}/../ops-tensor")
  get_filename_component(OPTENSOR_SOURCE_PATH
                         ${PROJECT_SOURCE_DIR}/../ops-tensor REALPATH)
  execute_process(
    COMMAND git rev-parse HEAD
    WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
    OUTPUT_VARIABLE OPTENSOR_SOURCE_HEAD
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE OPTENSOR_SOURCE_HEAD_RESULT
    ERROR_VARIABLE OPTENSOR_SOURCE_HEAD_ERROR
  )
  execute_process(
    COMMAND git status --porcelain --untracked-files=no
    WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
    OUTPUT_VARIABLE OPTENSOR_SOURCE_STATUS
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE OPTENSOR_SOURCE_STATUS_RESULT
    ERROR_VARIABLE OPTENSOR_SOURCE_STATUS_ERROR
  )
  if(NOT OPTENSOR_SOURCE_HEAD_RESULT EQUAL 0 OR
     NOT OPTENSOR_SOURCE_STATUS_RESULT EQUAL 0)
    message(FATAL_ERROR
            "Failed to inspect sibling ops-tensor: "
            "${OPTENSOR_SOURCE_HEAD_ERROR}${OPTENSOR_SOURCE_STATUS_ERROR}")
  endif()
  if(NOT OPTENSOR_SOURCE_HEAD STREQUAL OPTENSOR_TAG_ID OR
     NOT OPTENSOR_SOURCE_STATUS STREQUAL "")
    message(FATAL_ERROR
            "Sibling ops-tensor must be clean and at pinned SHA ${OPTENSOR_TAG_ID}; "
            "found HEAD ${OPTENSOR_SOURCE_HEAD} with status '${OPTENSOR_SOURCE_STATUS}'")
  endif()
  message(STATUS "Find ops-tensor source dir: ${OPTENSOR_SOURCE_PATH}")
  get_filename_component(TENSOR_API
 	                       ${ASCEND_DIR}/${SYSTEM_PREFIX}/asc  REALPATH)
elseif(EXISTS "${CANN_3RD_LIB_PATH}/ops-tensor")
  get_filename_component(OPTENSOR_SOURCE_PATH
                         ${CANN_3RD_LIB_PATH}/ops-tensor REALPATH)
  message(STATUS "Find ops-tensor source dir: ${OPTENSOR_SOURCE_PATH}")

  execute_process(
    COMMAND git fetch origin ${OPTENSOR_TAG_ID} --depth=1
    WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
    TIMEOUT 20
    RESULT_VARIABLE FETCH_RESULT
    ERROR_VARIABLE FETCH_ERROR
    OUTPUT_QUIET
  )

  if(FETCH_RESULT EQUAL 0)
    set(CHECKOUT_REF "FETCH_HEAD")
    message(STATUS "ops-tensor fetched ${OPTENSOR_TAG_ID}")
  else()
    set(CHECKOUT_REF "${OPTENSOR_TAG_ID}")
    message(WARNING "Git fetch failed (network unavailable?), checkout to cached ${OPTENSOR_TAG_ID}")
  endif()

  execute_process(
    COMMAND git checkout ${CHECKOUT_REF}
    WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
    RESULT_VARIABLE CHECKOUT_RESULT
    ERROR_VARIABLE CHECKOUT_ERROR
    OUTPUT_QUIET
  )
  if(NOT CHECKOUT_RESULT EQUAL 0)
    message(FATAL_ERROR "Git checkout failed: ${CHECKOUT_ERROR}")
  endif()

  get_filename_component(TENSOR_API
                         ${ASCEND_DIR}/${SYSTEM_PREFIX}/asc REALPATH)
else()
  execute_process(
    COMMAND git remote get-url origin
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    OUTPUT_VARIABLE GIT_REMOTE_URL
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(GIT_REMOTE_URL MATCHES "^git@|^ssh://")
    set(OPTENSOR_GIT_URL "git@gitcode.com:cann/ops-tensor.git")
    message(STATUS "[ThirdPartyLib][ops-tensor] using SSH protocol: ${OPTENSOR_GIT_URL}")
  else()
    set(OPTENSOR_GIT_URL "https://gitcode.com/cann/ops-tensor.git")
    message(STATUS "[ThirdPartyLib][ops-tensor] using HTTPS protocol: ${OPTENSOR_GIT_URL}")
  endif()
  set(OPTENSOR_SOURCE_PATH ${CANN_3RD_LIB_PATH}/ops-tensor)
  file(MAKE_DIRECTORY ${OPTENSOR_SOURCE_PATH})
  execute_process(
    COMMAND git init
    WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
    RESULT_VARIABLE OPTENSOR_INIT_RESULT
    ERROR_VARIABLE OPTENSOR_INIT_ERROR
    OUTPUT_QUIET
  )
  execute_process(
    COMMAND git remote add origin ${OPTENSOR_GIT_URL}
    WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
    RESULT_VARIABLE OPTENSOR_REMOTE_RESULT
    ERROR_VARIABLE OPTENSOR_REMOTE_ERROR
    OUTPUT_QUIET
  )
  execute_process(
    COMMAND git fetch origin ${OPTENSOR_TAG_ID} --depth=1
    WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
    TIMEOUT 20
    RESULT_VARIABLE OPTENSOR_FETCH_RESULT
    ERROR_VARIABLE OPTENSOR_FETCH_ERROR
    OUTPUT_QUIET
  )
  execute_process(
    COMMAND git checkout --detach FETCH_HEAD
    WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
    RESULT_VARIABLE OPTENSOR_CHECKOUT_RESULT
    ERROR_VARIABLE OPTENSOR_CHECKOUT_ERROR
    OUTPUT_QUIET
  )
  if(NOT OPTENSOR_INIT_RESULT EQUAL 0 OR
     NOT OPTENSOR_REMOTE_RESULT EQUAL 0 OR
     NOT OPTENSOR_FETCH_RESULT EQUAL 0 OR
     NOT OPTENSOR_CHECKOUT_RESULT EQUAL 0)
    message(FATAL_ERROR
            "[ThirdPartyLib][ops-tensor] failed to fetch pinned SHA ${OPTENSOR_TAG_ID}: "
            "${OPTENSOR_INIT_ERROR}${OPTENSOR_REMOTE_ERROR}"
            "${OPTENSOR_FETCH_ERROR}${OPTENSOR_CHECKOUT_ERROR}")
  endif()

  get_filename_component(TENSOR_API
                         ${ASCEND_DIR}/${SYSTEM_PREFIX}/asc REALPATH)
endif()
