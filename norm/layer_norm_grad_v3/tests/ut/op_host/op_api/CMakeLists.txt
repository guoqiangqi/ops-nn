# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/
 	  	 
message(STATUS "=== Debug: target_sources add test_aclnn_layer_norm_backward")
add_modules_ut_sources(HOSTNAME ${OP_API_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})

if(UT_TEST_ALL OR OP_API_UT)
    # 子目录不进入 add_modules_ut_sources 的 test_aclnn_*.cpp 收集范围。
    # 独立链接故障注入桩，避免改变其他 op_api UT 的 L0 行为；被测入口直接编译产品源码。
    set(LAYER_NORM_BACKWARD_STATUS_UT ${PKG_NAME}_layer_norm_backward_status_ut)
    add_executable(${LAYER_NORM_BACKWARD_STATUS_UT}
        status_failure/test_layer_norm_backward_status.cpp
        ../../../../op_host/op_api/aclnn_layer_norm_backward.cpp
        ${UT_PATH}/op_api/stub/opdev/platform.cpp
        ${UT_PATH}/op_api/stub/opdev/op_executor.cpp
    )
    add_dependencies(${LAYER_NORM_BACKWARD_STATUS_UT} json)
    target_include_directories(${LAYER_NORM_BACKWARD_STATUS_UT} PRIVATE
        ${UT_PATH}/op_api/stub
        ${UT_PATH}/op_api/op_api_ut_common/inc
        ${OPS_NN_COMMON_INC}
        ${OPAPI_INCLUDE}
        ${ASCEND_DIR}/include
        ${ASCEND_DIR}/pkg_inc
        ${ASCEND_DIR}/include/aclnn
        ${ASCEND_DIR}/include/aclnnop
    )
    target_compile_options(${LAYER_NORM_BACKWARD_STATUS_UT} PRIVATE ${UT_DEBUG_FLAG} -fno-access-control)
    target_link_directories(${LAYER_NORM_BACKWARD_STATUS_UT} PRIVATE ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64)
    target_link_libraries(${LAYER_NORM_BACKWARD_STATUS_UT} PRIVATE
        $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
        $<BUILD_INTERFACE:dlog_headers>
        op_api_ut_common
        nnopbase
        gtest
        graph
        platform
        register
        opp_registry
        rt2_registry
    )
    # 标准 nn_op_api_ut 依赖 cases_obj；因此常规 build.sh -u --opapi 也会构建本目标。
    add_dependencies(${OP_API_MODULE_NAME}_cases_obj ${LAYER_NORM_BACKWARD_STATUS_UT})
    if(ENABLE_UT_EXEC)
        set(layer_norm_backward_status_env "LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}")
        if(ENABLE_ASAN)
            execute_process(
                COMMAND ${CMAKE_C_COMPILER} -print-file-name=libasan.so
                OUTPUT_VARIABLE layer_norm_backward_status_asan
                OUTPUT_STRIP_TRAILING_WHITESPACE
                RESULT_VARIABLE layer_norm_backward_status_asan_result
            )
            execute_process(
                COMMAND ${CMAKE_C_COMPILER} -print-file-name=libstdc++.so
                OUTPUT_VARIABLE layer_norm_backward_status_stdc
                OUTPUT_STRIP_TRAILING_WHITESPACE
                RESULT_VARIABLE layer_norm_backward_status_stdc_result
            )
            if(NOT layer_norm_backward_status_asan_result EQUAL 0 OR
               NOT layer_norm_backward_status_stdc_result EQUAL 0)
                message(FATAL_ERROR "无法查询故障回归测试需要的 ASAN/C++ 运行库")
            endif()
            list(APPEND layer_norm_backward_status_env
                "LD_PRELOAD=${layer_norm_backward_status_asan}:${layer_norm_backward_status_stdc}"
                "ASAN_OPTIONS=detect_leaks=0"
            )
        endif()
        # 此目标有自己的 L0 桩，不预加载 opapi_math 的固定成功桩。
        add_custom_command(TARGET ${LAYER_NORM_BACKWARD_STATUS_UT} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E env ${layer_norm_backward_status_env}
                    $<TARGET_FILE:${LAYER_NORM_BACKWARD_STATUS_UT}> "--gtest_filter=*"
            COMMENT "运行 LayerNormBackward 第一段错误传播回归"
            VERBATIM
        )
    endif()
endif()
