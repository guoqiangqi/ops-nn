# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# LpNormReduceV2 -- PyPTO-Pro kernel 接入（AscendC 工程方式）
#
# PyPTO算子接入两步（须在 add_modules_sources 之前调用）：
#   1) require_pypto_pro：环境中没有 pypto_pro 时告警并跳过本算子，避免 configure 失败
#   2) enable_pypto_kernel：configure 阶段对 op_kernel/lp_norm_reduce_v2.py 做 codegen，
#      生成 LpNormReduceV2Tiling_tiling.h 与 LpNormReduceV2TilingKey_tilingkey.h，
#      其目录经 pypto_include_tiling_gen() 注入 tiling 目标的 include 路径，
#      由 lp_norm_reduce_v2_tiling.cpp 显式 include；同时把本算子登记为 PyPTO 算子，
#      build 阶段 wrapper 调用 pypto_compile_op 按 (TilingKey, datatype) 组合编出 kernel 二进制。
require_pypto_pro(lp_norm_reduce_v2)
enable_pypto_kernel(lp_norm_reduce_v2)

# tiling 源放在 op_host/ 直下（add_example_pypto 同款布局）：tiling 是纯 host
# 代码，任何 soc 下都应被收集——pre-push/CI 的 UT 阶段以默认 soc（ascend910b）
# configure 时，arch 子目录匹配（find_value_by_key）会漏收 tiling 导致注册缺失。
# TILING_DIR arch35 与 COMPUTE_UNIT 等长声明（二者必须一一对应），arch35/
# 目录本身不存在不影响：tiling 收集的 glob 总会命中 op_host/ 直下。
# ascend950 的 kernel 归属仍由 COMPUTE_UNIT ascend950 声明。
add_modules_sources(
    HOSTNAME ${OPHOST_NAME}
    MODE PRIVATE
    DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE lp_norm_reduce_v2
    ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ascend950
    TILING_DIR arch35
)

# UT 收集：add_modules_sources（op_host 目录模式）不带 UT 收集（add_all_modules_sources
# 才有），这里按 lp_norm_v2 家族同款方式显式收集算子根 tests/ut/op_host 下的用例。
if(UT_TEST_ALL OR OP_HOST_UT)
    add_modules_ut_sources(HOSTNAME ${OP_TILING_MODULE_NAME} MODE PRIVATE
                           DIR ${CMAKE_CURRENT_SOURCE_DIR}/../tests/ut/op_host)
    add_modules_ut_sources(HOSTNAME ${OP_INFERSHAPE_MODULE_NAME} MODE PRIVATE
                           DIR ${CMAKE_CURRENT_SOURCE_DIR}/../tests/ut/op_host)
endif()
