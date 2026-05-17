# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
set(OPTENSOR_TAG_ID 66186294b92970f9f1a044619b15637d65edf8cb)

if(EXISTS "${PROJECT_SOURCE_DIR}/../ops-tensor")
  message(STATUS "DEBUG: PROJECT_SOURCE_DIR = ${PROJECT_SOURCE_DIR}")
  message(STATUS "DEBUG: Raw path before REALPATH = ${PROJECT_SOURCE_DIR}/../ops-tensor")
  message(STATUS "DEBUG: EXISTS check result = TRUE")
  
  get_filename_component(OPTENSOR_SOURCE_PATH
                         ${PROJECT_SOURCE_DIR}/../ops-tensor REALPATH)
  
  message(STATUS "DEBUG: OPTENSOR_SOURCE_PATH after REALPATH = ${OPTENSOR_SOURCE_PATH}")
  
  execute_process(
    COMMAND test -d ${PROJECT_SOURCE_DIR}/../ops-tensor
    RESULT_VARIABLE TEST_RAW_RESULT
  )
  message(STATUS "DEBUG: test -d raw path result = ${TEST_RAW_RESULT}")
  
  execute_process(
    COMMAND test -d ${OPTENSOR_SOURCE_PATH}
    RESULT_VARIABLE TEST_REALPATH_RESULT
  )
  message(STATUS "DEBUG: test -d realpath result = ${TEST_REALPATH_RESULT}")
  
  execute_process(
    COMMAND readlink -f ${PROJECT_SOURCE_DIR}/../ops-tensor
    OUTPUT_VARIABLE READLINK_OUTPUT
    ERROR_VARIABLE READLINK_ERROR
    RESULT_VARIABLE READLINK_RESULT
  )
  message(STATUS "DEBUG: readlink -f output = ${READLINK_OUTPUT}")
  message(STATUS "DEBUG: readlink result = ${READLINK_RESULT}")
  
  message(STATUS "Find ops-tensor source dir: ${OPTENSOR_SOURCE_PATH}")
  
  execute_process(
    COMMAND ls -la ${PROJECT_SOURCE_DIR}/../ops-tensor
    OUTPUT_VARIABLE SYMLINK_INFO
    ERROR_VARIABLE LS_ERROR
  )
  message(STATUS "Symlink info for ops-tensor:\n${SYMLINK_INFO}")
  
  execute_process(
    COMMAND ls -la ${OPTENSOR_SOURCE_PATH}
    OUTPUT_VARIABLE OPTENSOR_DIR_FILES
    ERROR_VARIABLE LS_ERROR2
    RESULT_VARIABLE LS_RESULT2
  )
  if(LS_RESULT2 EQUAL 0)
    message(STATUS "Files in ops-tensor dir (${OPTENSOR_SOURCE_PATH}):\n${OPTENSOR_DIR_FILES}")
  else()
    message(STATUS "ERROR: Cannot list ops-tensor dir (${OPTENSOR_SOURCE_PATH}) - directory does not exist or is broken symlink")
    message(STATUS "LS error: ${LS_ERROR2}")
  endif()
  
  execute_process(
    COMMAND python3 ${PROJECT_SOURCE_DIR}/scripts/util/find_commit.py 
                    --repo-path "${PROJECT_SOURCE_DIR}/../ops-tensor" 
                    --commit "${OPTENSOR_TAG_ID}"
    OUTPUT_VARIABLE COMMIT_ID
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_VARIABLE SCRIPT_ERROR
    RESULT_VARIABLE SCRIPT_RESULT
  )
  message(STATUS "Script output: ${SCRIPT_ERROR}")
  message(STATUS "COMMIT_ID: ${COMMIT_ID}")
  if(NOT SCRIPT_RESULT EQUAL 0)
    message(FATAL_ERROR "Failed to find internal commit id: ${SCRIPT_ERROR}")
  endif()

  execute_process(
    COMMAND git checkout ${COMMIT_ID}
    WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
    RESULT_VARIABLE EXEC_RESULT
    OUTPUT_VARIABLE EXEC_INFO
    ERROR_VARIABLE EXEC_ERROR
  )
  if(${EXEC_RESULT})
    message(FATAL_ERROR "Git checkout failed! error: ${EXEC_ERROR}")
  endif()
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
  include(FetchContent)

  FetchContent_Declare(
    ops-tensor
    GIT_REPOSITORY ${OPTENSOR_GIT_URL}
    GIT_TAG ${OPTENSOR_TAG_ID}
    GIT_PROGRESS TRUE
    SOURCE_DIR ${CANN_3RD_LIB_PATH}/ops-tensor)

  FetchContent_Populate(ops-tensor)

  set(OPTENSOR_SOURCE_PATH ${CANN_3RD_LIB_PATH}/ops-tensor)

endif()
