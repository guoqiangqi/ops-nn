# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_kernel_sources(
    COMPUTE_UNITS ascend910b
    AUTO_SYNC false
)

add_kernel_sources(
    KERNEL_SRC arch35/flat_quant.cpp
    COMPUTE_UNITS ascend950 ascend350 ascend960dt ascend960pr
    AUTO_SYNC false
    OPTIONS  "-DENABLE_CV_COMM_VIA_SSBUF=true"
)

# --cce-no-dcache-flush: 尾部 DCCI 改 DCI，要求 kernel 内无标量直写 GM（本算子输出均走 MTE3）
add_kernel_sources(
    KERNEL_SRC flat_quant.cpp
    COMPUTE_UNITS ascend5162
    AUTO_SYNC false
    OPTIONS "-DFORCE_TILING_CONST_PROPAGATION" "--cce-no-dcache-flush"
)
