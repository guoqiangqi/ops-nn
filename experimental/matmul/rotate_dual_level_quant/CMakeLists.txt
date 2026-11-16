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

# A same-named legacy Tensor kernel still uses whole-task AIV rotation. Check an
# explicit marker before its header is included, rather than accepting its name.
set(_rdlq_pipeline_abi 0)
set(_rdlq_kernel "${OPTENSOR_SOURCE_PATH}/include/blaze/gemm/kernel/kernel_rotate_dual_level_quant.h")
if(EXISTS "${_rdlq_kernel}")
    file(STRINGS "${_rdlq_kernel}" _rdlq_abi_marker
        REGEX "^#define[ \t]+BLAZE_ROTATE_DUAL_LEVEL_QUANT_PIPELINE_ABI[ \t]+4([ \t]|$)")
    if(_rdlq_abi_marker)
        set(_rdlq_pipeline_abi 4)
    endif()
endif()
message(STATUS "RotateDualLevelQuant Tensor pipeline ABI: ${_rdlq_pipeline_abi} (required: 4)")

# Metadata/empty builds remain available while Tensor ABI 4 is being developed.
# Nonempty execution also requires SDK compilation and A5 validation.
add_kernel_sources(
    KERNEL_SRC arch35/rotate_dual_level_quant.cpp
    COMPUTE_UNITS ascend950
    SIMPLIFIED_KEY None
    AUTO_SYNC false
    OPTIONS "--cce-no-dcache-flush" "-DENABLE_CV_COMM_VIA_SSBUF=true"
        "-DNN_ROTATE_DUAL_LEVEL_QUANT_PIPELINE_ABI=${_rdlq_pipeline_abi}"
)
