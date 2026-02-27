# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
SET(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/..)
add_library(ifmr SHARED
            ${CANN_ROOT}/ops/built-in/tbe/impl/ascendc/ifmr/ifmr.cpp
            ./test_ifmr.cpp
)

target_compile_options(ifmr PRIVATE -g -include ${CMAKE_CURRENT_SOURCE_DIR}/test_ifmr.h)

target_include_directories(ifmr PRIVATE
                          ${ASCEND_DIR}/opensdk/opensdk/gtest/include
                          ${ASCEND_DIR}/compiler/tikcpp/tikcfw
                          ${ASCEND_DIR}/compiler/tikcpp/tikcfw/impl
                          ${ASCEND_DIR}/compiler/tikcpp/tikcfw/interface
                          ${CMAKE_CURRENT_SOURCE_DIR}/ifmr
)
target_link_libraries(ifmr PRIVATE
                      $<BUILD_INTERFACE:intf_llt_pub_asan>
                      -Wl,--whole-archive
                      -Wl,--no-as-needed
                      ${PRIVATE_L}
                      -Wl,--as-needed
                      -Wl,--no-whole-archive
)