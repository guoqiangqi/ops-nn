# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 仅收集本目录顶层源文件；子目录 cube_utils/fusion_pass 由各自 CMakeLists 独立编入，避免源文件重复编译
file(GLOB OP_GRAPH_COMMON_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/*.cc)
if(OP_GRAPH_COMMON_SRCS)
    add_graph_plugin_modules()
    target_include_directories(${GRAPH_PLUGIN_NAME}_obj PRIVATE
        ${OPS_NN_DIR}/common/stub/inc/op_graph
    )
    # 桩生效 SoC 家族：950 族（ascend950/ascend350）与 960 族（ascend960dt/ascend960pr）；
    # 构建芯片列表含任一即注入平台宏，桩注册内容才编入（其余芯片产物不含桩、无 fe 符号引用）
    set(OP_GRAPH_STUB_SOC_LIST ascend950 ascend350 ascend960dt ascend960pr)
    set(OP_GRAPH_STUB_SOC_HIT FALSE)
    foreach(_stub_soc IN LISTS OP_GRAPH_STUB_SOC_LIST)
        if(_stub_soc IN_LIST ASCEND_COMPUTE_UNIT)
            set(OP_GRAPH_STUB_SOC_HIT TRUE)
        endif()
    endforeach()
    # 负控分支（test/stub-registration-fail）：注入值改为 0——配合 legacy_fusion_pass.cc
    # 的按值门控（defined() && 值），=0 时注册内容不编入，libopgraph_nn.so 零注册、
    # 零 fe 符号引用，用于"桩注册失败/缺失"场景的对照验证；勿合入产品线
    if(OP_GRAPH_STUB_SOC_HIT)
        set_source_files_properties(${OP_GRAPH_COMMON_SRCS} PROPERTIES
            COMPILE_DEFINITIONS OP_GRAPH_NN_STUB_ENABLED=0
        )
    endif()
    target_sources(${GRAPH_PLUGIN_NAME}_obj PRIVATE ${OP_GRAPH_COMMON_SRCS})
endif()
