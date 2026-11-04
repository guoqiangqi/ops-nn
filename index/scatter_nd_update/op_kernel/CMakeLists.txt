# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# A5(arch35)/A6(arch92) 共用顶层 scatter_nd_update_apt.cpp（opFile.value 机制），此处仅显式登记

add_kernel_sources(
    KERNEL_SRC scatter_nd_update.cpp
    COMPUTE_UNITS ascend910b ascend910_93
)

# arch22 与 arch51(5162) 的专属入口；其余 unit 维持框架默认解析，不改变既有行为。
add_kernel_sources(
    KERNEL_SRC arch51/scatter_nd_update_apt.cpp
    COMPUTE_UNITS ascend5162
)
