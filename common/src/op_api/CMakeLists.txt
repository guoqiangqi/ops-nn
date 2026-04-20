# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

if(BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG)
    npu_op_library(common_aclnn_obj ACLNN)
else()
    add_library(common_aclnn_obj OBJECT)
endif()
target_sources(common_aclnn_obj PRIVATE ${OPS_NN_DIR}/common/src/op_api/aclnn_util.cpp)
target_include_directories(common_aclnn_obj PRIVATE ${OPAPI_INCLUDE})
target_link_libraries(
      common_aclnn_obj
      PUBLIC $<BUILD_INTERFACE:$<IF:$<BOOL:${ENABLE_TEST}>,intf_llt_pub_asan_cxx17,intf_pub_cxx17>>
      PRIVATE $<BUILD_INTERFACE:adump_headers> $<BUILD_INTERFACE:dlog_headers>
)