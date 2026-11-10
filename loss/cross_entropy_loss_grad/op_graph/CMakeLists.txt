# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/

message(STATUS "=== Debug: start ops.loss.cross_entropy_loss_grad.graph_plugin.CMakeLists.txt ")
add_graph_plugin_sources()
# Generate an expanded A5 proto, leaving all other target schemas unchanged.
if(ASCEND_COMPUTE_UNIT STREQUAL "ascend950" AND NOT PREPROCESS_ONLY)
    get_target_property(ce_proto_headers ${GRAPH_PLUGIN_NAME}_proto_headers INTERFACE_SOURCES)
    list(REMOVE_ITEM ce_proto_headers "${CMAKE_CURRENT_SOURCE_DIR}/cross_entropy_loss_grad_proto.h")
    set_property(TARGET ${GRAPH_PLUGIN_NAME}_proto_headers PROPERTY INTERFACE_SOURCES "${ce_proto_headers}")
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/cross_entropy_loss_grad_proto.h" ce_a5_proto)
    string(REPLACE "#ifdef CROSS_ENTROPY_LOSS_A5_LSE" "#if 1" ce_a5_proto "${ce_a5_proto}")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/cross_entropy_loss_grad_proto.h" "${ce_a5_proto}")
    target_sources(${GRAPH_PLUGIN_NAME}_proto_headers INTERFACE "${CMAKE_CURRENT_BINARY_DIR}/cross_entropy_loss_grad_proto.h")
endif()
