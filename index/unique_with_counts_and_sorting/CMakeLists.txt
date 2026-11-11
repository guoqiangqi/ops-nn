# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 设置算子定义时支持的芯片架构（ascend950/ascend350 同属 dav_3510，ascend960dt 属 dav_9201，ascend960pr 属 dav_9202）
set(SUPPORT_NPU_ARCH "dav_3510" "dav_9201" "dav_9202")
set(SUPPORT_TILING_DIR "arch35" "arch35" "arch35")
# op_api 复用 index/unique 提供的 UniqueCommon::CanUseUniqueWithCountsAndSortingAicore，
# 必须显式声明依赖，否则单算子/增量编译时 libcust_opapi.so 会缺失该符号。
add_all_modules_sources(OPTYPE unique_with_counts_and_sorting ACLNNTYPE aclnn_exclude
    DEPENDENCIES kth_value unique_consecutive unique
    NPU_ARCH ${SUPPORT_NPU_ARCH}
    TILING_DIR ${SUPPORT_TILING_DIR}
    DISABLE_IN_OPP TRUE)
if(TARGET ${OPHOST_NAME}_tiling_obj)
    target_sources(${OPHOST_NAME}_tiling_obj PRIVATE op_host/unique_with_counts_and_sorting_def.cpp)
endif()
