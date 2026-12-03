# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for full text of the License.
# ----------------------------------------------------------------------------

# PyPTO算子接入（须在 add_modules_sources 之前调用）：
#   1) require_pypto_pro：环境中没有pypto_pro时告警并跳过本算子，避免configure失败
#   2) enable_pypto_kernel：configure阶段对op_kernel/lrn_grad.py做codegen，生成tiling/tilingkey
#      头文件，其目录经 pypto_include_tiling_gen() 注入tiling目标的include路径，由
#      lrn_grad_tiling.cpp 显式include；同时把本算子登记为PyPTO算子，使其wrapper改为调用
#      pypto_compile_op
#
# PyPTO codegen 当前仅支持 ascend950（dav-3510）。build.sh 的预配置pass不带
# --soc（默认 ascend910b 等无arch映射的芯片），此时跳过codegen，仅在实际
# 目标芯片包含 ascend950 时启用；无映射芯片上本算子不产kernel二进制。
set(_LRN_GRAD_PYPTO_SOC "")
foreach(_unit ${ASCEND_COMPUTE_UNIT})
    if(_unit MATCHES "ascend950")
        list(APPEND _LRN_GRAD_PYPTO_SOC ${_unit})
    endif()
endforeach()
if(_LRN_GRAD_PYPTO_SOC)
    require_pypto_pro(lrn_grad)
    enable_pypto_kernel(lrn_grad)
else()
    message(STATUS "lrn_grad: skip pypto codegen for compute unit '${ASCEND_COMPUTE_UNIT}' (no pypto arch mapping)")
endif()

# 收集op_host下的def/tiling/infershape源；op_graph由算子根目录op_graph/自动收集
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE lrn_grad ACLNNTYPE aclnn_exclude)
