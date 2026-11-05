# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if(UT_TEST_ALL OR OP_HOST_UT)
    add_modules_ut_sources(HOSTNAME ${OP_FRAMEWORK_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    # Reuse the product's SDK-proto generation instead of supplying a test schema.
    if(TARGET ${ONNX_PLUGIN_NAME}_obj AND TARGET ${OP_FRAMEWORK_MODULE_NAME}_cases_obj)
        get_target_property(_deformable_onnx_sources ${ONNX_PLUGIN_NAME}_obj SOURCES)
        list(FILTER _deformable_onnx_sources INCLUDE REGEX "/ge_onnx[.]pb[.]h$")
        list(LENGTH _deformable_onnx_sources _deformable_onnx_proto_count)
        if(NOT _deformable_onnx_proto_count EQUAL 1)
            message(FATAL_ERROR "Deformable ONNX UT requires the product SDK protobuf header")
        endif()
        list(GET _deformable_onnx_sources 0 _deformable_onnx_header)
        string(REGEX REPLACE "[.]h$" ".cc" _deformable_onnx_source "${_deformable_onnx_header}")
        set_source_files_properties("${_deformable_onnx_source}" PROPERTIES GENERATED TRUE)
        add_dependencies(${OP_FRAMEWORK_MODULE_NAME}_cases_obj ${ONNX_PLUGIN_NAME}_obj)
        target_sources(${OP_FRAMEWORK_MODULE_NAME}_cases_obj PRIVATE "${_deformable_onnx_source}")
        # Match the product ONNX target's C++14 protobuf/absl string_view ABI.
        set_property(SOURCE "${_deformable_onnx_source}"
            "${CMAKE_CURRENT_SOURCE_DIR}/test_deformable_conv2d_onnx_plugin.cpp"
            APPEND PROPERTY COMPILE_OPTIONS -std=c++14)
        target_link_libraries(${OP_FRAMEWORK_MODULE_NAME}_cases_obj PRIVATE ascend_protobuf_static)
        target_link_libraries(${OP_FRAMEWORK_MODULE_NAME}_static_lib PRIVATE ascend_protobuf_static)
    endif()
endif()
