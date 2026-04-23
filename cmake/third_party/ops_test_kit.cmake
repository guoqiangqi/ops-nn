# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if(EXISTS "${CANN_3RD_LIB_PATH}/ops-test-kit")
  get_filename_component(OPSTEST_TTK_SOURCE_PATH
                         ${CANN_3RD_LIB_PATH}/ops-test-kit REALPATH)
  message(STATUS "Find ops-test-kit source dir: ${OPSTEST_TTK_SOURCE_PATH}")
else()
  if(EXISTS "${PROJECT_SOURCE_DIR}/build/_deps/opstest-subbuild")
    file(REMOVE_RECURSE ${PROJECT_SOURCE_DIR}/build/_deps/opstest-subbuild)
  endif()
  include(FetchContent)

  FetchContent_Declare(
    opstest
    GIT_REPOSITORY https://gitcode.com/cann/ops-test-kit.git
    GIT_PROGRESS TRUE
    SOURCE_DIR ${CANN_3RD_LIB_PATH}/ops-test-kit)

  FetchContent_Populate(opstest)

  set(OPSTEST_TTK_SOURCE_PATH ${CANN_3RD_LIB_PATH}/ops-test-kit)

  message(STATUS "ops-test-kit downloaded to: ${OPSTEST_TTK_SOURCE_PATH}")
endif()