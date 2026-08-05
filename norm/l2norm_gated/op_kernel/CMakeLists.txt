# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# 与 x_ops 原始构建一致的 kernel 编译选项（x_ops add_ops_compile_options 的等价物）。
# 用于保证迁移后精度与原版 x_ops 对齐。
add_kernel_sources(
    KERNEL_SRC l2norm_gated.cpp
    COMPUTE_UNITS ascend910b
    AUTO_SYNC true
    OPTIONS "--cce-auto-sync=on" "-Wno-deprecated-declarations" "-Werror" "-Wno-error=option-ignored"
)