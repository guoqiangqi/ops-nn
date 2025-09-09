# Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
# This File is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
# Please refer to the Licence for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

cmake_minimum_required(VERSION 3.16)

## add opapi ut runtime stub so
file(GLOB_RECURSE runtime_stub_src RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} *.cpp)
add_library(runtime_stub SHARED ${runtime_stub_src})

target_include_directories(runtime_stub PRIVATE
        ${ASCEND_DIR}/include/experiment/runtime
        ${ASCEND_DIR}/include/experiment/msprof
        ${ASCEND_DIR}/opensdk/opensdk/include/runtime
        )

target_link_libraries(runtime_stub PRIVATE
        $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
        c_sec
        gmock
        op_api_ut_stub_inc
        )
