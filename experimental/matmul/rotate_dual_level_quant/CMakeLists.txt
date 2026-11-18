# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set(SUPPORT_COMPUTE_UNIT "ascend950")
set(SUPPORT_TILING_DIR "arch35")
add_all_modules_sources(
    ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
    TILING_DIR ${SUPPORT_TILING_DIR}
    DISABLE_IN_OPP TRUE
)

# Check the selected Tensor implementation, not only the presence of its header.
set(_rdlq_pipeline_abi 0)
set(_rdlq_kernel "${OPTENSOR_SOURCE_PATH}/include/blaze/gemm/kernel/kernel_rotate_dual_level_quant.h")
if(EXISTS "${_rdlq_kernel}")
    file(STRINGS "${_rdlq_kernel}" _rdlq_abi_marker
        REGEX "^#define[ \t]+BLAZE_ROTATE_DUAL_LEVEL_QUANT_PIPELINE_ABI[ \t]+[0-9]+([ \t]|$)")
    list(LENGTH _rdlq_abi_marker _rdlq_abi_marker_count)
    if(_rdlq_abi_marker_count EQUAL 1)
        string(REGEX REPLACE "^#define[ \t]+BLAZE_ROTATE_DUAL_LEVEL_QUANT_PIPELINE_ABI[ \t]+([0-9]+).*" "\\1"
            _rdlq_pipeline_abi "${_rdlq_abi_marker}")
    endif()
endif()
message(STATUS "RotateDualLevelQuant Tensor pipeline ABI: ${_rdlq_pipeline_abi} (required: 5), source: ${OPTENSOR_SOURCE_PATH}")

# The outer kernel requires a matching Tensor ABI at compile time.
# Device validation is performed after building this pipeline.
add_kernel_sources(
    KERNEL_SRC arch35/rotate_dual_level_quant.cpp
    COMPUTE_UNITS ascend950
    SIMPLIFIED_KEY None
    AUTO_SYNC false
    OPTIONS "--cce-no-dcache-flush" "-DENABLE_CV_COMM_VIA_SSBUF=true"
        "-DNN_ROTATE_DUAL_LEVEL_QUANT_PIPELINE_ABI=${_rdlq_pipeline_abi}"
)
