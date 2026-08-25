# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_all_modules_sources(
    ACLNNTYPE aclnn_exclude
)

add_kernel_sources(
    COMPUTE_UNITS ascend910b ascend910_93
    SIMPLIFIED_KEY None
    AUTO_SYNC false
)

add_kernel_sources(
    KERNEL_SRC arch35/matmul_emu_split_weight.cpp
    COMPUTE_UNITS ascend950
    SIMPLIFIED_KEY None
    AUTO_SYNC false
)

set(MATMUL_EMU_SPLIT_WEIGHT_CATLASS_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel")
if(NOT EXISTS "${MATMUL_EMU_SPLIT_WEIGHT_CATLASS_INCLUDE_DIR}/catlass/catlass.hpp")
    message(FATAL_ERROR
        "MatmulEmuSplitWeight requires the vendored Catlass source under "
        "op_kernel/catlass and op_kernel/tla. Please make sure the directories are complete.")
endif()

add_ops_compile_options(
    MatmulEmuSplitWeight
    COMPUTE_UNIT ascend910b1 ascend910_9391
    OPTIONS -I${MATMUL_EMU_SPLIT_WEIGHT_CATLASS_INCLUDE_DIR}
)
