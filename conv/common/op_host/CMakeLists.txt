# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE common ACLNNTYPE aclnn_exclude)

if(TARGET ${OPHOST_NAME}_tiling_obj)
    string(FIND "${ASCEND_COMPUTE_UNIT}" "mc62cm12a" FORMAT_FILTER_SOC_INDEX)
    if(NOT ${FORMAT_FILTER_SOC_INDEX} EQUAL -1)
        target_compile_definitions(${OPHOST_NAME}_tiling_obj PRIVATE FORMAT_FILTER=4)
    endif()
endif()
