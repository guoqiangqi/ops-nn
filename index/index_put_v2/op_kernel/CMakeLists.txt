# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# A5 keeps the mainline kernel entry in arch35.
add_kernel_sources(
    KERNEL_SRC arch35/index_put_v2_apt.cpp
    COMPUTE_UNITS ascend950 ascend350
    SIMPLIFIED_KEY 0
    IMPL_MODE high_performance
    AUTO_SYNC false
    OPTIONS "--cce-no-dcache-flush"
)

# A6 adds SIMD DMA dispatch while reusing the mainline kernel implementations.
add_kernel_sources(
    KERNEL_SRC arch92/index_put_v2_apt.cpp
    COMPUTE_UNITS ascend960dt ascend960pr
    SIMPLIFIED_KEY 0
    IMPL_MODE high_performance
    AUTO_SYNC false
    OPTIONS "--cce-no-dcache-flush"
)
