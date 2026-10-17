# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# LpNormReduceV2 -- PyPTO-Pro kernel 接入（AscendC 工程方式，in_infer_v2 同款组织）
#
# 交付仅 ascend950：kernel 归属由 COMPUTE_UNIT ascend950 声明，tiling 位于
# op_host/arch35/（arch 匹配收集，非 dav_3510 芯片不编译 tiling，也不产
# kernel/信息库产物），def/infershape 为芯片无关 host 代码、所有目标都编译
# （与 in_infer_v2 完全一致）。
#
# PyPTO 接入两步（须在 add_modules_sources 之前调用）：
#   1) require_pypto_pro：环境中没有 pypto_pro 时告警并跳过 codegen，避免 configure 失败
#   2) enable_pypto_kernel：configure 阶段对 op_kernel/lp_norm_reduce_v2.py 做 codegen，
#      生成 LpNormReduceV2Tiling_tiling.h 与 LpNormReduceV2TilingKey_tilingkey.h，
#      其目录经 pypto_include_tiling_gen() 注入 tiling 目标的 include 路径，
#      由 arch35/lp_norm_reduce_v2_tiling.cpp 显式 include；同时把本算子登记为
#      PyPTO 算子，build 阶段 wrapper 调用 pypto_compile_op 按 (TilingKey, datatype)
#      组合编出 kernel 二进制。
#      soc->arch 映射仅覆盖 950/910b/910_93/350，其余 soc（310p、kirin 等 CI 任务
#      会以不同 soc 重复构建）必须跳过 codegen（否则 FATAL）；tiling 的 arch 匹配
#      机制保证这些 soc 上 tiling 不被收集，def/infershape 芯片无关照常编译。
if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950" OR "${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend350")
    require_pypto_pro(lp_norm_reduce_v2)
    enable_pypto_kernel(lp_norm_reduce_v2)
endif()

add_modules_sources(
    HOSTNAME ${OPHOST_NAME}
    MODE PRIVATE
    DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE lp_norm_reduce_v2
    ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ascend950
    TILING_DIR arch35
)
