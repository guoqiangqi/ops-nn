# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

add_graph_plugin_sources()

# opbuild generates an aclnn_exclude proto header from OpDef during the first
# configure pass. LpNormReduce is already declared in the public
# ops_proto_nn.h, so replace that generated header during build.sh's second
# configure pass. This preserves the per-op include path without exposing a
# second REG_OP definition in the installed custom package.
if(ENABLE_CUSTOM AND NOT ENABLE_GEN_ACLNN)
    set(LP_NORM_REDUCE_GEN_PROTO ${ASCEND_AUTOGEN_PATH}/exc/lp_norm_reduce_proto.h)
    if(EXISTS ${LP_NORM_REDUCE_GEN_PROTO})
        configure_file(${CMAKE_CURRENT_SOURCE_DIR}/lp_norm_reduce_proto.h
                       ${LP_NORM_REDUCE_GEN_PROTO} COPYONLY)
    endif()
endif()
