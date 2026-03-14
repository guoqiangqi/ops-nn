# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# Fixpipe Fusion Pass Library
set(FIXPIPE_FUSION_PASS_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/fixpipe_common.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fixpipe_ability_process_pass.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fixpipe_pre_quant_pass.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fixpipe_relu_quant_pass.cc
)

# Include directories (GE/metadef/runtime headers come from graph_plugin target in cmake/func.cmake)
set(FIXPIPE_FUSION_PASS_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# Add fixpipe sources to graph plugin
if(TARGET ${GRAPH_PLUGIN_NAME}_obj)
    target_sources(${GRAPH_PLUGIN_NAME}_obj PRIVATE ${FIXPIPE_FUSION_PASS_SOURCES})
    target_include_directories(${GRAPH_PLUGIN_NAME}_obj PRIVATE ${FIXPIPE_FUSION_PASS_INCLUDE_DIRS})
    message(STATUS "Added fixpipe fusion passes to ${GRAPH_PLUGIN_NAME}_obj")
else()
    # Fallback: create object library if graph plugin is not available
    add_library(fixpipe_fusion_pass OBJECT ${FIXPIPE_FUSION_PASS_SOURCES})
    target_include_directories(fixpipe_fusion_pass PRIVATE ${FIXPIPE_FUSION_PASS_INCLUDE_DIRS})
    message(STATUS "Created fixpipe_fusion_pass object library")
endif()
