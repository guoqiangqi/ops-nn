# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 设置算子定义时支持的芯片类型
set(SUPPORT_COMPUTE_UNIT "ascend950" "ascend350" "ascend960dt")
# 设置每种芯片类型对应的tiling文件目录，即采用op_host目录下哪个文件夹下的tiling文件编译
set(SUPPORT_TILING_DIR "arch35" "arch35" "arch35")

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/op_graph/ctc_loss_v2_proto.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host/ctc_loss_v2_def.cpp")

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/op_graph/ctc_loss_v2_proto.h" ctc_loss_v2_proto_source)
string(REGEX MATCH "\\.ATTR\\(reduction, String, \"([^\"]+)\"\\)" ctc_loss_v2_proto_reduction_match
    "${ctc_loss_v2_proto_source}")
set(ctc_loss_v2_proto_reduction_default "${CMAKE_MATCH_1}")

file(READ "${CMAKE_CURRENT_SOURCE_DIR}/op_host/ctc_loss_v2_def.cpp" ctc_loss_v2_opdef_source)
string(REGEX MATCH "this->Attr\\(\"reduction\"\\).*\\.String\\(\"([^\"]+)\"\\)"
    ctc_loss_v2_opdef_reduction_match "${ctc_loss_v2_opdef_source}")
set(ctc_loss_v2_opdef_reduction_default "${CMAKE_MATCH_1}")

if(NOT ctc_loss_v2_proto_reduction_match OR NOT ctc_loss_v2_opdef_reduction_match)
    message(FATAL_ERROR "Unable to read CTCLossV2 reduction defaults from Proto and OpDef")
endif()
if(NOT "${ctc_loss_v2_proto_reduction_default}" STREQUAL "${ctc_loss_v2_opdef_reduction_default}")
    message(FATAL_ERROR "CTCLossV2 reduction defaults differ: Proto=${ctc_loss_v2_proto_reduction_default}, OpDef=${ctc_loss_v2_opdef_reduction_default}")
endif()

add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE ctc_loss_v2 ACLNNTYPE aclnn_exclude
                    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR} DISABLE_IN_OPP TRUE DEPENDENCIES ctc_loss_v3)
