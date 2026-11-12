# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 950及已有960平台使用NpuArch，其他平台保留原SoC配置。
set(SUPPORT_NPU_ARCH "dav_3510" "dav_9201" "dav_9202")
set(SUPPORT_ARCH_TILING_DIR "arch35" "arch35" "arch35")
set(SUPPORT_COMPUTE_UNIT "mc62" "ascend350")
set(SUPPORT_TILING_DIR "arch35" "arch35")
if(ASCEND_COMPUTE_UNIT MATCHES "^ascend(950|960dt|960pr)$")
    set(SUPPORT_PLATFORM_ARGS NPU_ARCH ${SUPPORT_NPU_ARCH} TILING_DIR ${SUPPORT_ARCH_TILING_DIR})
else()
    set(SUPPORT_PLATFORM_ARGS COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR})
endif()
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE scatter_elements ACLNNTYPE aclnn_exclude ${SUPPORT_PLATFORM_ARGS} DISABLE_IN_OPP TRUE DEPENDENCIES scatter_elements_v2 scatter_update tf_scatter_add scatter_nd_add sort_lib HOSTCPU TRUE)

add_kernel_sources(
    KERNEL_SRC scatter_elements_apt.cpp
    COMPUTE_UNITS dav_9201 dav_9202
    AUTO_SYNC false
    OPTIONS "--cce-no-dcache-flush"
)
