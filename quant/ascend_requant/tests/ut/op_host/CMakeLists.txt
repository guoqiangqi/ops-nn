# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/

message(STATUS "=== Debug: start ops.quant.ascend_requant.tests.ut.op_host.CMakeLists.txt ")

if(UT_TEST_ALL OR OP_HOST_UT)
    add_modules_ut_sources(HOSTNAME ${OP_TILING_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    add_modules_ut_sources(HOSTNAME ${OP_INFERSHAPE_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})

    # Same-source include pattern: test_ascend_requant_tiling.cpp directly
    # #includes "ascend_requant_tiling_arch35.cpp" (from op_host/arch35/).
    # ASCEND_REQUANT_TILING_UT macro excludes CANN IMPL_OP_OPTILING registration
    # and orchestrator code to avoid CANN link dependencies.
    # Add include paths and macro definition to the tiling UT cases target.
    if(TARGET ${OP_TILING_MODULE_NAME}_cases_obj)
        target_include_directories(${OP_TILING_MODULE_NAME}_cases_obj PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/arch35
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_kernel/arch35
            ${CMAKE_CURRENT_SOURCE_DIR}/../../..
        )
        target_compile_definitions(${OP_TILING_MODULE_NAME}_cases_obj PRIVATE
            ASCEND_REQUANT_TILING_UT
            # The test file defines its own main(); the UT framework's
            # test_op_host_main.cpp also provides main(). Rename the test's
            # main to avoid multiple-definition link error.
            main=ut_disabled_main
        )
    endif()
endif()
