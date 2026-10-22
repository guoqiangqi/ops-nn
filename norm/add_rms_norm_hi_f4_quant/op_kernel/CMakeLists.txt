# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 编译选项依据：
# 编译选项参照 AddRmsNormDynamicMxQuant 原始配置（d6ea6e038）：
# -mllvm -cce-aicore-dcci-before-kernel-end=false：AUTO_SYNC=false 下由 kernel 自管 cache
# 一致性，关闭编译器在 kernel 末尾自动插入的全量 dcache clean，避免冗余的全缓存操作。
# ascend960dt（arch92/DAV_9201）上使用 -mllvm 直传后端形式：驱动级 --cce-no-dcache-flush
# 依赖 subTarget 支持 DCI 指令，不支持时会被 ccec 静默忽略（参考 lstm_block_cell、
# quant_batch_matmul_v4 的 ascend960 配置）。
add_kernel_sources(
    KERNEL_SRC add_rms_norm_hi_f4_quant_apt.cpp
    COMPUTE_UNITS ascend960dt
    AUTO_SYNC false
    OPTIONS "-mllvm -cce-aicore-dcci-before-kernel-end=false" "--cce-simd-vf-fusion=false"
)
