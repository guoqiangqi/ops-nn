# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# A2/A3（Ascend910B / Ascend910_93，DAV_2201，Ascend C 高阶 API）：编译顶层 fused_sgd.cpp
add_kernel_sources(
    COMPUTE_UNITS ascend910b ascend910_93
    AUTO_SYNC false
)
# A5（Ascend950 / DAV_3510，arch35 RegBase）：编译 arch35/fused_sgd.cpp
add_kernel_sources(
    KERNEL_SRC arch35/fused_sgd.cpp
    COMPUTE_UNITS ascend950
    AUTO_SYNC false
    OPTIONS "--cce-no-dcache-flush"
)
