# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 设置算子定义时支持的芯片类型（arch22: 910b/910_93/910 使用 op_kernel 根目录入口）
set(SUPPORT_COMPUTE_UNIT "ascend910b" "ascend910_93" "ascend910" "mc62" "dav_3510")
# 设置每种芯片类型对应的tiling文件目录，即采用op_host目录下哪个文件夹下的tiling文件编译
set(SUPPORT_TILING_DIR "arch22" "arch22" "arch22" "arch35" "arch35")

add_all_modules_sources(
    ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
    TILING_DIR ${SUPPORT_TILING_DIR}
    DISABLE_IN_OPP TRUE
)

add_kernel_sources(
    COMPUTE_UNITS ascend910b ascend910_93
    AUTO_SYNC false
)

add_kernel_sources(
    KERNEL_SRC hard_swish_grad_v2.cpp
    COMPUTE_UNITS ascend910
    AUTO_SYNC false
)

add_kernel_sources(
    KERNEL_SRC arch35/hard_swish_grad_v2.cpp
    COMPUTE_UNITS dav_3510 mc62
    AUTO_SYNC false
)
