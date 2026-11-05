# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if(UT_TEST_ALL OR OP_HOST_UT)
    if(NOT TARGET ${OP_FRAMEWORK_MODULE_NAME}_cases_obj)
        add_framework_ut_modules(${OP_FRAMEWORK_MODULE_NAME})
        target_sources(${OP_FRAMEWORK_MODULE_NAME}_cases_obj PRIVATE ${PROJECT_SOURCE_DIR}/tests/ut/empty.cpp)
    endif()
    # Keep generated sources and their C++14 ABI properties in their owning directory.
    # Source properties are directory-scoped with the project's CMake 3.16 policies.
    if(TARGET ${ONNX_PLUGIN_NAME}_obj)
        get_target_property(_deformable_onnx_sources ${ONNX_PLUGIN_NAME}_obj SOURCES)
        list(FILTER _deformable_onnx_sources INCLUDE REGEX "/ge_onnx[.]pb[.]h$")
        list(LENGTH _deformable_onnx_sources _deformable_onnx_proto_count)
        if(NOT _deformable_onnx_proto_count EQUAL 1)
            message(FATAL_ERROR "Deformable ONNX UT requires the product SDK protobuf header")
        endif()
        list(GET _deformable_onnx_sources 0 _deformable_onnx_header)
        string(REGEX REPLACE "[.]h$" ".cc" _deformable_onnx_source "${_deformable_onnx_header}")
        set_source_files_properties("${_deformable_onnx_source}" PROPERTIES GENERATED TRUE)
        add_library(deformable_onnx_ut_obj OBJECT
            "${_deformable_onnx_source}"
            "${CMAKE_CURRENT_SOURCE_DIR}/test_deformable_conv2d_onnx_plugin.cpp")
        add_dependencies(deformable_onnx_ut_obj ${ONNX_PLUGIN_NAME}_obj)
        target_include_directories(deformable_onnx_ut_obj PRIVATE
            $<TARGET_PROPERTY:${OP_FRAMEWORK_MODULE_NAME}_cases_obj,INCLUDE_DIRECTORIES>)
        target_compile_definitions(deformable_onnx_ut_obj PRIVATE
            $<TARGET_PROPERTY:${OP_FRAMEWORK_MODULE_NAME}_cases_obj,COMPILE_DEFINITIONS>)
        target_compile_options(deformable_onnx_ut_obj PRIVATE
            $<TARGET_PROPERTY:${OP_FRAMEWORK_MODULE_NAME}_cases_obj,COMPILE_OPTIONS>)
        set_target_properties(deformable_onnx_ut_obj PROPERTIES
            CXX_STANDARD 14 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
        target_link_libraries(deformable_onnx_ut_obj PRIVATE ascend_protobuf_static)
        target_sources(${OP_FRAMEWORK_MODULE_NAME}_static_lib PRIVATE $<TARGET_OBJECTS:deformable_onnx_ut_obj>)
        target_link_libraries(${OP_FRAMEWORK_MODULE_NAME}_static_lib PRIVATE ascend_protobuf_static)
    endif()
endif()
