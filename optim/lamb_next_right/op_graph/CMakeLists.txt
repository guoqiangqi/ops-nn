# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

message(STATUS "=== Debug: start ops.optim.lamb_next_right.op_graph.CMakeLists.txt ")
add_graph_plugin_sources()

# GE loads legacy prototype libraries before inserting Cast nodes. A verifier
# linked only into *_rt2.0.so is not used by this graph validation pass.
if(ENABLE_CUSTOM)
  add_library(lamb_next_right_ge_verify SHARED lamb_next_right_verify.cpp)
  target_include_directories(lamb_next_right_ge_verify PRIVATE
    $<TARGET_PROPERTY:${GRAPH_PLUGIN_NAME}_obj,INCLUDE_DIRECTORIES>)
  target_compile_definitions(lamb_next_right_ge_verify PRIVATE
    LOG_CPP OPS_UTILS_LOG_SUB_MOD_NAME="GRAPH_PLUGIN")
  target_link_libraries(lamb_next_right_ge_verify PRIVATE
    intf_pub_cxx17 dlog_headers graph register
    $<TARGET_OBJECTS:opbase_util_objs>)
  set_target_properties(lamb_next_right_ge_verify PROPERTIES
    OUTPUT_NAME lamb_next_right_opsproto)
  install(TARGETS lamb_next_right_ge_verify
    LIBRARY DESTINATION ${OPPROTO_LIB_INSTALL_DIR})
endif()
