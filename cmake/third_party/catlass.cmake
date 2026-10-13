# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
set(CATLASS_TAG_ID 769cd40a8716b28650b6bebb08db4834eea4462f) # v2.0.0

if(EXISTS "${PROJECT_SOURCE_DIR}/../catlass")
  get_filename_component(CATLASS_SOURCE_PATH
                         ${PROJECT_SOURCE_DIR}/../catlass REALPATH)
  message(STATUS "Find catlass source dir: ${CATLASS_SOURCE_PATH}")
elseif(EXISTS "${CANN_3RD_LIB_PATH}/catlass")
  get_filename_component(CATLASS_SOURCE_PATH
                         ${CANN_3RD_LIB_PATH}/catlass REALPATH)
  message(STATUS "Find catlass source dir: ${CATLASS_SOURCE_PATH}")

  execute_process(
    COMMAND git fetch origin ${CATLASS_TAG_ID} --depth=1
    WORKING_DIRECTORY ${CATLASS_SOURCE_PATH}
    TIMEOUT 20
    RESULT_VARIABLE FETCH_RESULT
    ERROR_VARIABLE FETCH_ERROR
    OUTPUT_QUIET
  )

  if(FETCH_RESULT EQUAL 0)
    set(CHECKOUT_REF "FETCH_HEAD")
    message(STATUS "catlass fetched ${CATLASS_TAG_ID}")
  else()
    set(CHECKOUT_REF "${CATLASS_TAG_ID}")
    message(WARNING "Git fetch failed (network unavailable?), checkout to cached ${CATLASS_TAG_ID}")
  endif()

  execute_process(
    COMMAND git checkout ${CHECKOUT_REF}
    WORKING_DIRECTORY ${CATLASS_SOURCE_PATH}
    RESULT_VARIABLE CHECKOUT_RESULT
    ERROR_VARIABLE CHECKOUT_ERROR
    OUTPUT_QUIET
  )
  if(NOT CHECKOUT_RESULT EQUAL 0)
    message(FATAL_ERROR "Git checkout failed: ${CHECKOUT_ERROR}")
  endif()

  execute_process(
    COMMAND git submodule update --init --recursive --no-fetch
    WORKING_DIRECTORY ${CATLASS_SOURCE_PATH}
    RESULT_VARIABLE SUBMODULE_RESULT
    OUTPUT_QUIET ERROR_QUIET
  )
  if(NOT SUBMODULE_RESULT EQUAL 0)
    message(STATUS "catlass submodule: local cache insufficient, fetching from remote")
    execute_process(
      COMMAND git submodule update --init --recursive
      WORKING_DIRECTORY ${CATLASS_SOURCE_PATH}
      TIMEOUT 20
      RESULT_VARIABLE SUBMODULE_RESULT
      ERROR_VARIABLE SUBMODULE_ERROR
      OUTPUT_QUIET
    )
    if(NOT SUBMODULE_RESULT EQUAL 0)
      message(WARNING "catlass submodule update failed: ${SUBMODULE_ERROR}")
    else()
      message(STATUS "catlass submodule update")
    endif()
  endif()

else()
  if(EXISTS "${CMAKE_BINARY_DIR}/_deps/catlass-subbuild")
    file(REMOVE_RECURSE "${CMAKE_BINARY_DIR}/_deps/catlass-subbuild")
  endif()
  include(FetchContent)

  execute_process(
    COMMAND git remote get-url origin
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    OUTPUT_VARIABLE GIT_REMOTE_URL
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(GIT_REMOTE_URL MATCHES "^git@|^ssh://")
    set(CATLASS_GIT_URL "git@gitcode.com:cann/catlass.git")
    message(STATUS "[ThirdPartyLib][catlass] using SSH protocol: ${CATLASS_GIT_URL}")
  else()
    set(CATLASS_GIT_URL "https://gitcode.com/cann/catlass.git")
    message(STATUS "[ThirdPartyLib][catlass] using HTTPS protocol: ${CATLASS_GIT_URL}")
  endif()

  include(FetchContent)

  FetchContent_Declare(
    catlass
    GIT_REPOSITORY ${CATLASS_GIT_URL}
    GIT_TAG ${CATLASS_TAG_ID}
    GIT_PROGRESS TRUE
    SOURCE_DIR ${CANN_3RD_LIB_PATH}/catlass)

  FetchContent_Populate(catlass)

  set(CATLASS_SOURCE_PATH ${CANN_3RD_LIB_PATH}/catlass)

  execute_process(
    COMMAND git submodule update --init --recursive
    WORKING_DIRECTORY ${CATLASS_SOURCE_PATH}
    RESULT_VARIABLE SUBMODULE_RESULT
    ERROR_VARIABLE SUBMODULE_ERROR
    OUTPUT_QUIET
  )
  if(NOT SUBMODULE_RESULT EQUAL 0)
    message(FATAL_ERROR "[ThirdPartyLib][catlass] Git submodule update failed: ${SUBMODULE_ERROR}")
  else()
    message(STATUS "[ThirdPartyLib][catlass] Git submodule update")
  endif()
endif()

set(CATLASS ${CATLASS_SOURCE_PATH})
set(CATLASS_DIR ${CATLASS_SOURCE_PATH})
