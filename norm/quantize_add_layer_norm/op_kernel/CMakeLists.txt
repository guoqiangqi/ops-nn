# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_kernel_sources(
    COMPUTE_UNITS dav_2201 dav_3003 dav_3113
    AUTO_SYNC false
)

add_kernel_sources(
    KERNEL_SRC arch35/quantize_add_layer_norm.cpp
    COMPUTE_UNITS dav_3510
    AUTO_SYNC false
)

add_kernel_sources(
    KERNEL_SRC arch35/quantize_add_layer_norm.cpp
    COMPUTE_UNITS dav_9201 dav_9202
)
