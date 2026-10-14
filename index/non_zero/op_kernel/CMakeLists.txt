# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# A2/A3（ascend910b/ascend910_93，arch22）：自 index/non_zero_v3 迁移的 NonZero kernel
# 入口（两遍扫描 + rank1 向量快路径），入口名与 opFile/算子目录名一致（non_zero）。
add_kernel_sources(
    KERNEL_SRC non_zero.cpp
    COMPUTE_UNITS ascend910b ascend910_93
)

# A5（ascend950，arch35）：原 regbase 实现入口保持不变。
add_kernel_sources(
    KERNEL_SRC non_zero_apt.cpp
    COMPUTE_UNITS ascend950
)
