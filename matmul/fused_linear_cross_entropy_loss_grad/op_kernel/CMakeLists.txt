# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# fused_linear_cross_entropy_loss_grad kernel 源分发（DESIGN.md §2.2【新增文件】）：
# 块1：910b/910_93 → 根目录默认源（缺省参数与现状严格一致；本算子此前无 op_kernel/CMakeLists.txt，
#       该块仅显式固定缺省路径，不改变既有编译行为，A2/3 隔离回归以双 soc binary diff 为空验收）；
# 块2：ascend950 → arch35 隔离源（全部缺省编译选项）。
#
# 【P-1/P-3 POC 实测定稿】：
#   - SIMPLIFIED_KEY 取缺省 "0"——None 会使本算子被排除出 binary_info_config.json
#     （gen_binary_info_config.py del_null_simply_key_op 分支），运行时报 561112 "does not has any
#     binary"；950 运行时支持 mode 0 签名匹配（built-in 596 算子同模式），本算子单 kernel per 签名，
#     无需 diy 多 kernel 键（tbmm/gemm_v3 用 None+diy 因其多 kernel 变体）。
#   - AUTO_SYNC/OPTIONS 取缺省（--cce-auto-sync 使能）——"950 MIX + AUTO_SYNC false" 为仓内无先例
#     组合（950 既有 AUTO_SYNC false 先例均为 AIC_ONLY），实测该组合下 AIV 分区不执行（U 未写入、
#     BT=0 weightGradOut 未清零、GEMM 消费脏内存导致输出非确定）。950 MIX 先例（conv3d_v2/
#     conv3d_transpose_v2，无 add_kernel_sources 定制 → 默认 auto-sync + 显式 CrossCore/SyncAll）
#     与本算子段间 SyncAll<false> 显式同步方式一致，回归默认选项。

add_kernel_sources(
    COMPUTE_UNITS ascend910b ascend910_93
)

add_kernel_sources(
    KERNEL_SRC arch35/fused_linear_cross_entropy_loss_grad.cpp
    COMPUTE_UNITS ascend950
)
