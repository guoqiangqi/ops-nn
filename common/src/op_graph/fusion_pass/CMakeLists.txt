# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in root of software repository for full text
# of the License.
# ----------------------------------------------------------------------------

# 量化融合pass需链接register/ge_compiler(PassReceiver注册机制),
# 编入graph_plugin目标(与conv/下的融合pass同一编译目标, C++17+完整链接链)
if(NOT TARGET graph_plugin_nn_obj)
    add_graph_plugin_modules()
endif()
target_sources(graph_plugin_nn_obj PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/quant_bias_optimize_switch_fusion_pass.cpp)
