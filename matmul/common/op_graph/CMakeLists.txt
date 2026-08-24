# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
#/

message(STATUS "=== Debug: start ops.matmul.common.op_graph.CMakeLists.txt ")
add_graph_plugin_sources()

# Compile cube_fp16_t.cc into graph_plugin to ensure ops::tagFp16 symbols are available
# in libcust_opsproto_rt2.0.so (cube_utils_nn_util_obj is only linked into libopgraph_nn.so)
if(TARGET ${GRAPH_PLUGIN_NAME}_obj)
    target_sources(${GRAPH_PLUGIN_NAME}_obj PRIVATE
        ${CMAKE_SOURCE_DIR}/common/graph_fusion/cube_utils/cube_fp16_t.cc)
endif()
