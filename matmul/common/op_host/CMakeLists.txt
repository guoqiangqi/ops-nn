# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/

add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE common ACLNNTYPE aclnn_exclude)

# batch_matmul_util.cpp 调用 l0op::TransposeBatchMatMul, 实现位于 transpose_batch_mat_mul 算子的 op_api;
# 当该算子不在本次编译范围(如 --ops=flat_quant 的 vendor/UT/example 构建)时需补入同一目标,
# 否则 libcust_opapi.so / nn_op_api_ut 链接出现未定义符号
set(_tbmm_l0_src ${CMAKE_CURRENT_SOURCE_DIR}/../../transpose_batch_mat_mul/op_api/transpose_batch_mat_mul.cpp)
if(TARGET ${OPHOST_NAME}_opapi_obj)
  get_target_property(_common_opapi_srcs ${OPHOST_NAME}_opapi_obj SOURCES)
  if(NOT _tbmm_l0_src IN_LIST _common_opapi_srcs)
    target_sources(${OPHOST_NAME}_opapi_obj PRIVATE ${_tbmm_l0_src})
  endif()
endif()
