# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
set(OPTENSOR_TAG_ID bde36ffadf960840853ab782753c2f49b43c54fe)

if(EXISTS "${PROJECT_SOURCE_DIR}/../ops-tensor")
  get_filename_component(OPTENSOR_SOURCE_PATH
                         ${PROJECT_SOURCE_DIR}/../ops-tensor REALPATH)
  message(STATUS "Find ops-tensor source dir: ${OPTENSOR_SOURCE_PATH}")
  get_filename_component(TENSOR_API
                         ${PROJECT_SOURCE_DIR}/../../asc/asc-devkit  REALPATH)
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

  # Check submodule status to determine update strategy
  execute_process(
    COMMAND git submodule status
    WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
    OUTPUT_VARIABLE SUBMODULE_STATUS_RAW
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
    RESULT_VARIABLE SUBMODULE_STATUS_RESULT
  )

  if(SUBMODULE_STATUS_RAW MATCHES "^-")
    # Submodule not initialized, need full init + update (requires network)
    message(STATUS "ops-tensor submodule not initialized, performing full init")
    execute_process(
      COMMAND git submodule update --init --recursive
      WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
      TIMEOUT 20
      RESULT_VARIABLE SUBMODULE_RESULT
      ERROR_VARIABLE SUBMODULE_ERROR
      OUTPUT_QUIET
    )
    if(NOT SUBMODULE_RESULT EQUAL 0)
      message(WARNING "ops-tensor Git submodule init failed: ${SUBMODULE_ERROR}")
    else()
      message(STATUS "ops-tensor submodule initialized and updated")
    endif()
  elseif(SUBMODULE_STATUS_RAW MATCHES "^\\+")
    # Submodule initialized but at wrong commit, try --no-fetch first (reuse local cache)
    message(STATUS "ops-tensor submodule at wrong commit, trying local update first")
    execute_process(
      COMMAND git submodule update --recursive --no-fetch
      WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
      RESULT_VARIABLE SUBMODULE_NOFETCH_RESULT
      ERROR_VARIABLE SUBMODULE_NOFETCH_ERROR
      OUTPUT_QUIET
    )
    if(SUBMODULE_NOFETCH_RESULT EQUAL 0)
      message(STATUS "ops-tensor submodule updated from local cache")
    else()
      # Local cache insufficient, fall back to network fetch
      message(STATUS "ops-tensor submodule local update failed, fetching from remote")
      execute_process(
        COMMAND git submodule update --init --recursive
        WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
        TIMEOUT 20
        RESULT_VARIABLE SUBMODULE_RESULT
        ERROR_VARIABLE SUBMODULE_ERROR
        OUTPUT_QUIET
      )
      if(NOT SUBMODULE_RESULT EQUAL 0)
        message(WARNING "ops-tensor Git submodule update failed: ${SUBMODULE_ERROR}")
      else()
        message(STATUS "ops-tensor submodule updated from remote")
      endif()
    endif()
  else()
    # Submodule already at correct commit, skip update
    message(STATUS "ops-tensor submodule already at correct version, skipping update")
  endif()
  get_filename_component(TENSOR_API  "${OPTENSOR_SOURCE_PATH}/include/tensor_api"  REALPATH)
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
    set(OPTENSOR_GIT_URL "https://gitcode.com/liuyufan0725/ops-tensor.git")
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

  execute_process(
    COMMAND git submodule update --init --recursive
    WORKING_DIRECTORY ${OPTENSOR_SOURCE_PATH}
    RESULT_VARIABLE SUBMODULE_RESULT
    ERROR_VARIABLE SUBMODULE_ERROR
    OUTPUT_QUIET
  )
  if(NOT SUBMODULE_RESULT EQUAL 0)
    message(FATAL_ERROR "[ThirdPartyLib][ops-tensor] Git submodule update failed: ${SUBMODULE_ERROR}")
  else()
    message(STATUS "[ThirdPartyLib][ops-tensor] Git submodule update")
    get_filename_component(TENSOR_API  "${OPTENSOR_SOURCE_PATH}/include/tensor_api"  REALPATH)
  endif()
endif()
