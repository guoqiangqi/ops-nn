# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_all_modules_sources(
    ACLNNTYPE aclnn_exclude
)

set(MATMUL_EMU_SPLIT_WEIGHT_CATLASS_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/arch22")
if(NOT EXISTS "${MATMUL_EMU_SPLIT_WEIGHT_CATLASS_INCLUDE_DIR}/catlass/catlass.hpp")
    message(FATAL_ERROR
        "MatmulEmuSplitWeight requires the vendored Catlass source under "
        "op_kernel/arch22/catlass and op_kernel/arch22/tla. Please make sure the directories are complete.")
endif()

if(DEFINED ASCEND_KERNEL_SRC_DST)
    file(MAKE_DIRECTORY "${ASCEND_KERNEL_SRC_DST}/common")
    file(COPY
        "${MATMUL_EMU_SPLIT_WEIGHT_CATLASS_INCLUDE_DIR}/catlass"
        "${MATMUL_EMU_SPLIT_WEIGHT_CATLASS_INCLUDE_DIR}/tla"
        DESTINATION "${ASCEND_KERNEL_SRC_DST}/common"
    )
endif()

add_kernel_sources(
    KERNEL_SRC arch22/matmul_emu_split_weight.cpp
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

set(_mesw_gen_options "${OPS_NN_DIR}/scripts/util/ascendc_gen_options.py")
if(EXISTS "${_mesw_gen_options}" AND DEFINED ASCEND_AUTOGEN_PATH AND DEFINED CUSTOM_COMPILE_OPTIONS)
    execute_process(
        COMMAND ${ASCEND_PYTHON_EXECUTABLE} ${_mesw_gen_options}
                ${ASCEND_AUTOGEN_PATH}/${CUSTOM_COMPILE_OPTIONS}
                MatmulEmuSplitWeight
                ascend910b1 ascend910_9391
                -I${MATMUL_EMU_SPLIT_WEIGHT_CATLASS_INCLUDE_DIR}
        RESULT_VARIABLE _mesw_gen_options_rc
        OUTPUT_VARIABLE _mesw_gen_options_out
        ERROR_VARIABLE _mesw_gen_options_err
    )
    if(_mesw_gen_options_rc)
        message(FATAL_ERROR
            "write MatmulEmuSplitWeight compile options failed: ${_mesw_gen_options_err}")
    endif()
endif()
