# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 双入口按芯片互斥注册(与 inplace_scatter_add / cross_entropy_loss_grad 同款):
# 非 A5 编译共享入口 op_kernel/scatter_list.cpp(KERNEL_SRC 缺省即该文件),
# A5(regbase 系)编译 arch35 的 SIMT 独立实现。两者不同时进同一芯片的构建,
# 故共享源文件无需任何 __NPU_ARCH__ 门控。
add_kernel_sources(
    COMPUTE_UNITS ascend910b ascend910_93 ascend310p kirinx90 kirin9030
    AUTO_SYNC false
)

add_kernel_sources(
    KERNEL_SRC arch35/scatter_list.cpp
    COMPUTE_UNITS ascend950
    AUTO_SYNC false
)
