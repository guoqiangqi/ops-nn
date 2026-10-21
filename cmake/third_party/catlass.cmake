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
    COMMAND git cat-file -e "${CATLASS_TAG_ID}^{commit}"
    WORKING_DIRECTORY ${CATLASS_SOURCE_PATH}
    RESULT_VARIABLE HAS_COMMIT
    OUTPUT_QUIET
    ERROR_QUIET
  )

  if(NOT HAS_COMMIT STREQUAL "0")
    execute_process(
      COMMAND git fetch origin ${CATLASS_TAG_ID} --depth=1
      WORKING_DIRECTORY ${CATLASS_SOURCE_PATH}
      TIMEOUT 60
      RESULT_VARIABLE FETCH_RESULT
      ERROR_VARIABLE FETCH_ERROR
      OUTPUT_QUIET
    )

    execute_process(
      COMMAND git cat-file -e "${CATLASS_TAG_ID}^{commit}"
      WORKING_DIRECTORY ${CATLASS_SOURCE_PATH}
      RESULT_VARIABLE HAS_COMMIT
      OUTPUT_QUIET
      ERROR_QUIET
    )

    if(NOT HAS_COMMIT STREQUAL "0")
      execute_process(
        COMMAND git rev-parse --is-shallow-repository
        WORKING_DIRECTORY ${CATLASS_SOURCE_PATH}
        OUTPUT_VARIABLE IS_SHALLOW
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
      )
      if(IS_SHALLOW STREQUAL "true")
        message(STATUS "catlass cache is shallow, trying to unshallow")
        execute_process(
          COMMAND git fetch --unshallow origin
          WORKING_DIRECTORY ${CATLASS_SOURCE_PATH}
          TIMEOUT 60
          RESULT_VARIABLE UNSHALLOW_RESULT
          ERROR_VARIABLE UNSHALLOW_ERROR
          OUTPUT_QUIET
        )
        if(NOT UNSHALLOW_RESULT STREQUAL "0")
          message(STATUS "catlass unshallow failed: ${UNSHALLOW_ERROR}")
        endif()
      endif()

      execute_process(
        COMMAND git cat-file -e "${CATLASS_TAG_ID}^{commit}"
        WORKING_DIRECTORY ${CATLASS_SOURCE_PATH}
        RESULT_VARIABLE HAS_COMMIT
        OUTPUT_QUIET
        ERROR_QUIET
      )
      if(NOT HAS_COMMIT STREQUAL "0")
        message(FATAL_ERROR
          "catlass ${CATLASS_TAG_ID} not present in cache and fetch failed: ${FETCH_ERROR}")
      endif()
    endif()
  endif()

  execute_process(
    COMMAND git checkout ${CATLASS_TAG_ID}
    WORKING_DIRECTORY ${CATLASS_SOURCE_PATH}
    RESULT_VARIABLE CHECKOUT_RESULT
    ERROR_VARIABLE CHECKOUT_ERROR
    OUTPUT_QUIET
  )
  if(NOT CHECKOUT_RESULT STREQUAL "0")
    message(FATAL_ERROR "Git checkout failed: ${CHECKOUT_ERROR}")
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

  FetchContent_Declare(
    catlass
    GIT_REPOSITORY ${CATLASS_GIT_URL}
    GIT_TAG ${CATLASS_TAG_ID}
    GIT_PROGRESS TRUE
    GIT_SUBMODULES ""
    SOURCE_DIR ${CANN_3RD_LIB_PATH}/catlass)

  FetchContent_Populate(catlass)

  set(CATLASS_SOURCE_PATH ${CANN_3RD_LIB_PATH}/catlass)
endif()

set(CATLASS ${CATLASS_SOURCE_PATH})
set(CATLASS_DIR ${CATLASS_SOURCE_PATH})
