# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
set(OPTENSOR_TAG_ID e26d04d4af676bff8ddac8242f39e01b8ec98a39)
set(OPTENSOR_GIT_URL https://gitcode.com/guiruoyu/ops-tensor.git)

if(EXISTS "${CANN_3RD_LIB_PATH}/ops-tensor/.git")
  get_filename_component(OPTENSOR_SOURCE_PATH
                         ${CANN_3RD_LIB_PATH}/ops-tensor REALPATH)
  message(STATUS "Find ops-tensor source dir: ${OPTENSOR_SOURCE_PATH}")
  execute_process(
    COMMAND git remote set-url origin ${OPTENSOR_GIT_URL}
    WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
    RESULT_VARIABLE SET_URL_RESULT
    ERROR_VARIABLE SET_URL_ERROR
    OUTPUT_QUIET
  )
  if(NOT SET_URL_RESULT EQUAL 0)
    message(WARNING "Set ops-tensor origin failed: ${SET_URL_ERROR}")
  endif()
  execute_process(
    COMMAND git fetch origin ${OPTENSOR_TAG_ID} --depth=1
    WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
    TIMEOUT 60
    RESULT_VARIABLE FETCH_RESULT
    ERROR_VARIABLE FETCH_ERROR
    OUTPUT_QUIET
  )
  if(FETCH_RESULT EQUAL 0)
    set(CHECKOUT_REF FETCH_HEAD)
    message(STATUS "ops-tensor fetched ${OPTENSOR_TAG_ID} from ${OPTENSOR_GIT_URL}")
  else()
    set(CHECKOUT_REF ${OPTENSOR_TAG_ID})
    message(WARNING "Git fetch failed, checkout cached ${OPTENSOR_TAG_ID}: ${FETCH_ERROR}")
  endif()
  execute_process(
    COMMAND git checkout ${CHECKOUT_REF}
    WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
    RESULT_VARIABLE EXEC_RESULT
    OUTPUT_VARIABLE EXEC_INFO
    ERROR_VARIABLE EXEC_ERROR
  )
  if(${EXEC_RESULT})
    message(FATAL_ERROR "Git checkout failed! error: ${EXEC_ERROR}")
  endif()
else()
  if(EXISTS "${CANN_3RD_LIB_PATH}/ops-tensor")
    file(REMOVE_RECURSE ${CANN_3RD_LIB_PATH}/ops-tensor)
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
