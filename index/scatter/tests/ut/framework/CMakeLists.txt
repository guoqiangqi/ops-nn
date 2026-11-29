# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if(UT_TEST_ALL OR OP_HOST_UT)
    if(NOT TARGET onnx)
        # UT 配置下 framework/ 插件源不进 onnxplugin 目标时无 onnx 目标；本目录用例直接 include
        # 插件源码，依赖生成的 onnx/proto/ge_onnx.pb.h，按 add_onnx_plugin_modules 同规则生成。
        protobuf_generate_external(onnx _scatter_fw_proto_cc _scatter_fw_proto_h
                                    TARGET ${ASCEND_DIR}/include/proto/ge_onnx.proto)
    endif()
    add_modules_ut_sources(HOSTNAME ${OP_FRAMEWORK_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    if(TARGET ${OP_FRAMEWORK_MODULE_NAME}_cases_obj)
        # 对齐 onnxplugin 目标：pb.h/abseil 头按 C++14 重整（absl 自有 string_view），
        # 与 libascend_protobuf.a 内嵌 abseil 符号一致；C++17 下别名 std::string_view 会导致链接失配
        set_target_properties(${OP_FRAMEWORK_MODULE_NAME}_cases_obj PROPERTIES
                              CXX_STANDARD 14 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
        if(TARGET onnx)
            add_dependencies(${OP_FRAMEWORK_MODULE_NAME}_cases_obj onnx)
        endif()
        if(TARGET ascend_protobuf_static)
            target_link_libraries(${OP_FRAMEWORK_MODULE_NAME}_cases_obj PRIVATE ascend_protobuf_static)
        endif()
    endif()
    if(TARGET ${OP_FRAMEWORK_MODULE_NAME}_static_lib AND TARGET ascend_protobuf_static)
        target_link_libraries(${OP_FRAMEWORK_MODULE_NAME}_static_lib PUBLIC ascend_protobuf_static)
    endif()
endif()
