# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.hiascend.com/hiascend/cann_open_source
# ----------------------------------------------------------------------------

# FusedWeightQuantMatMul：WeightQuantBatchMatmulV2 + Relu 融合算子（仅 1952/mc62，仅图模式）
# 薄封装复用 weight_quant_batch_matmul_v2 的 tiling/kernel；一期实现仅放开
# A16W8 PerChannel + 纯 relu 子集（能力 gate 在 checker/tiling/融合 pass 层，不改原型）。

add_all_modules_sources(
    ACLNNTYPE aclnn_exclude
    DEPENDENCIES weight_quant_batch_matmul_v2
)

add_kernel_sources(
    KERNEL_SRC arch35/fused_weight_quant_mat_mul.cpp
    COMPUTE_UNITS mc62
)
