# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# SyncResizeBilinearV2Grad：PyPTO Pro kernel（SPMD 确定性 per-output gather）。支持芯片：ascend950。
# 自 ops-cv 仓迁移而来（源目录 image/sync_resize_bilinear_v2_grad），接入方式参考本仓
# examples/add_example_pypto（PyPTO 算子接入先例）。
# 芯片支持由 op_host/sync_resize_bilinear_v2_grad_def.cpp 的 AICore().AddConfig("ascend950") 声明。
# tiling 源文件平铺于 op_host/（未按 arch 拆分目录），add_tiling_sources 会同时 glob op_host/
# 与 op_host/<TILING_DIR>/，故传入 TILING_DIR=arch35 不影响本算子 tiling 的收集。
#
# aclnn通路：本算子仅 GE 图模式接入，不提供 aclnn 接口，不生成 def 自动 aclnn 骨架，故 ACLNNTYPE
# 使用 aclnn_exclude（参考 pooling/adaptive_avg_pool2d 等仓内算子）。
#
# PyPTO算子接入两步（须在 add_all_modules_sources 之前调用）：
#   1) require_pypto_pro：环境中没有pypto_pro时告警并跳过本算子，避免configure失败
#   2) enable_pypto_kernel：configure阶段对op_kernel/sync_resize_bilinear_v2_grad.py做codegen，生成
#      SyncResizeBilinearV2GradTilingKey_tilingkey.h / SyncResizeBilinearV2GradTiling_tiling.h；
#      其目录经 add_tiling_sources 内的 pypto_include_tiling_gen() 注入tiling目标的include路径
#      （CMake 3.16 兼容），由tiling源文件显式include；同时把本算子登记为PyPTO算子，
#      使其wrapper改为调用pypto_compile_op
require_pypto_pro(sync_resize_bilinear_v2_grad)
enable_pypto_kernel(sync_resize_bilinear_v2_grad)

# add_all_modules_sources 自动推断host目录（本算子为op_host）并收集tests/ut下的UT源
set(SUPPORT_COMPUTE_UNIT "ascend950")
set(SUPPORT_TILING_DIR "arch35")
add_all_modules_sources(OPTYPE sync_resize_bilinear_v2_grad ACLNNTYPE aclnn_exclude
                        COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR})
