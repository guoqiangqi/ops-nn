# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
set(OPS_TEST_KIT_TAG_ID master)

if(EXISTS "${PROJECT_SOURCE_DIR}/build/third_party/ops-test-kit")
  get_filename_component(OPS_TEST_KIT_SOURCE_PATH
                         ${PROJECT_SOURCE_DIR}/build/third_party/ops-test-kit REALPATH)
  message(STATUS "Find ops-test-kit source dir: ${OPS_TEST_KIT_SOURCE_PATH}")
elseif(EXISTS "${CANN_3RD_LIB_PATH}/ops-test-kit")
  get_filename_component(OPS_TEST_KIT_SOURCE_PATH
                         ${CANN_3RD_LIB_PATH}/ops-test-kit REALPATH)
  message(STATUS "Find ops-test-kit source dir: ${OPS_TEST_KIT_SOURCE_PATH}")
  execute_process(
    COMMAND git checkout ${OPS_TEST_KIT_TAG_ID}
    WORKING_DIRECTORY ${OPS_TEST_KIT_SOURCE_PATH}
    RESULT_VARIABLE EXEC_RESULT
    OUTPUT_VARIABLE EXEC_INFO
    ERROR_VARIABLE EXEC_ERROR
  )
  if(${EXEC_RESULT})
    message(FATAL_ERROR "Git checkout failed! error: ${EXEC_ERROR}")
  endif()
else()
  if(EXISTS "${PROJECT_SOURCE_DIR}/build/_deps/ops-test-kit-subbuild")
    file(REMOVE_RECURSE ${PROJECT_SOURCE_DIR}/build/_deps/ops-test-kit-subbuild)
  endif()
  include(FetchContent)

  FetchContent_Declare(
    ops_test_kit
    GIT_REPOSITORY https://gitcode.com/cann/ops-test-kit.git
    GIT_TAG ${OPS_TEST_KIT_TAG_ID}
    GIT_PROGRESS TRUE
    SOURCE_DIR ${PROJECT_SOURCE_DIR}/build/third_party/ops-test-kit)

  FetchContent_Populate(ops_test_kit)

  set(OPS_TEST_KIT_SOURCE_PATH ${PROJECT_SOURCE_DIR}/build/third_party/ops-test-kit)
endif()