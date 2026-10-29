# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# PyPTO 内核（op_kernel/softmax_cross_entropy_loss.py 与 op_host/arch35 的 tiling、根目录
# def/infershape）仅覆盖 Ascend 950（def 仅注册 ascend950，kernel 显式 arch="a5"）；
# 其余平台本算子无任何实现，不参与编译。
#
# PyPTO算子接入两步（参照 examples/add_example_pypto，仅 950 生效）：
#   1) require_pypto_pro：环境中没有pypto_pro时告警并跳过本算子，避免configure失败
#   2) enable_pypto_kernel：configure阶段对op_kernel/softmax_cross_entropy_loss.py做codegen，
#      生成tiling/tilingkey头文件，其目录经 pypto_include_tiling_gen() 注入tiling目标的
#      include路径，由tiling源文件显式include；同时把本算子登记为PyPTO算子，
#      使其wrapper改为调用pypto_compile_op
# 注意 enable_pypto_kernel 必须在 add_all_modules_sources 之前调用
if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950")
    require_pypto_pro(softmax_cross_entropy_loss)
    enable_pypto_kernel(softmax_cross_entropy_loss)
    # tiling 位于 op_host/arch35（对齐仓内 arch35 布局）；kernel
    # （softmax_cross_entropy_loss.py）保留在 op_kernel 根目录——enable_pypto_kernel
    # 的 codegen 与 opc 交付路径均按根目录定位
    add_all_modules_sources(OPTYPE softmax_cross_entropy_loss ACLNNTYPE aclnn
                            COMPUTE_UNIT ascend950 TILING_DIR arch35)
else()
    # 非 950：本算子为全新算子（def 仅注册 ascend950），PyPTO 内核之外无 host/api
    # 内容需要编译（区别于存量算子：如 pdist 在其余平台由 CANN 内置实现承接，需保留
    # op_api 组合层编译），直接跳过。
    return()
endif()
