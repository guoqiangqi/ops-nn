# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if(UT_TEST_ALL OR OP_HOST_UT)
    add_modules_ut_sources(HOSTNAME ${OP_FRAMEWORK_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    # Generate ge_onnx.pb.h before compiling the parser tests in a clean build.
    add_dependencies(${OP_FRAMEWORK_MODULE_NAME}_cases_obj ${ONNX_PLUGIN_NAME}_obj)
    # NodeProto includes the generated ONNX protobuf header. Inherit its matching
    # repository headers rather than relying on a system protobuf installation.
    target_link_libraries(${OP_FRAMEWORK_MODULE_NAME}_cases_obj PRIVATE ascend_protobuf_static)
    target_link_libraries(${OP_FRAMEWORK_MODULE_NAME}_static_lib PRIVATE ascend_protobuf_static)
    # Match the ONNX plugin and the cached protobuf/Abseil string_view ABI.
    set_source_files_properties(test_fused_multi_conv2d_onnx_plugin.cpp PROPERTIES COMPILE_OPTIONS "-std=c++14")
endif()
