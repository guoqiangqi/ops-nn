# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_kernel_sources(
    KERNEL_SRC swiglu_group_quant.cpp
    COMPUTE_UNITS ascend950 ascend350
    AUTO_SYNC false
    OPTIONS -Wno-deprecated-declarations -Werror
)

# SwigluGroupQuantV2 shares this source directory with V1. Register its entry
# explicitly so the regular binary-kernel package contains both OpTypes.
if(ASCEND_COMPUTE_UNIT STREQUAL "ascend950")
    list(APPEND kernel_src_list "SwigluGroupQuantV2 ascend950 swiglu_group_quant_v2")
    list(APPEND simplified_key_list "SwigluGroupQuantV2 ascend950 0")
    list(APPEND impl_mode_list "SwigluGroupQuantV2 ascend950 high_performance,optional")
    list(APPEND auto_sync_list "SwigluGroupQuantV2 ascend950 false")
    list(APPEND option_list "SwigluGroupQuantV2 ascend950 -Wno-deprecated-declarations,-Werror")
    set(kernel_src_list ${kernel_src_list} CACHE INTERNAL "kernel_src")
    set(simplified_key_list ${simplified_key_list} CACHE INTERNAL "simplified_key")
    set(impl_mode_list ${impl_mode_list} CACHE INTERNAL "impl_mode")
    set(auto_sync_list ${auto_sync_list} CACHE INTERNAL "auto_sync")
    set(option_list ${option_list} CACHE INTERNAL "options")
endif()
