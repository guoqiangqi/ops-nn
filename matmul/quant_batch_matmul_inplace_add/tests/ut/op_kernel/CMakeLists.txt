# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    set(QBMMIA_UT_L0C_BYTES 65536)
    set(QBMMIA_UT_CMCT_BLOCK_COPY
        "${CMAKE_BINARY_DIR}/tbe/ascendc/common/cmct/block/block_mmad_a8w8_fixpipe_quant.h")
    set(QBMMIA_UT_CMCT_BLOCK_PATCH_STAMP "${CMAKE_CURRENT_BINARY_DIR}/qbmmia_cmct_block_patched.stamp")

    AddOpTestCase(quant_batch_matmul_inplace_add "ascend950pr_9599"
        "-DDTYPE_X1=hifloat8_t -DDTYPE_X2=hifloat8_t -DDTYPE_Y=float -DORIG_DTYPE_X1=DT_HIFLOAT8 -DORIG_DTYPE_X2=DT_HIFLOAT8 -DORIG_DTYPE_Y=DT_FLOAT -D__CCE_AICORE__=310"
        "MULTI_KERNEL_TARGET")

    # Patch copied CMCT block in build tree (CPU sim: LocalTensor tileSize is element count).
    add_custom_command(
        OUTPUT ${QBMMIA_UT_CMCT_BLOCK_PATCH_STAMP}
        VERBATIM
        COMMAND sed -i "s/0, AscendC::TOTAL_L0C_SIZE};/0, ${QBMMIA_UT_L0C_BYTES}U \\/ sizeof(L0CType)};/"
            "${QBMMIA_UT_CMCT_BLOCK_COPY}"
        COMMAND ${CMAKE_COMMAND} -E touch ${QBMMIA_UT_CMCT_BLOCK_PATCH_STAMP}
        DEPENDS ascendc_kernel_ut_common_src_copy_quant_batch_matmul_inplace_add
        COMMENT "Patch qbmmia kernel UT CMCT block L0C tile size (UT L0C=${QBMMIA_UT_L0C_BYTES} bytes)"
    )
    add_custom_target(qbmmia_ut_cmct_block_patch DEPENDS ${QBMMIA_UT_CMCT_BLOCK_PATCH_STAMP})

    set(QBMMIA_UT_KERNEL_OBJ_TARGET opkernel_test_quant_batch_matmul_inplace_add)
    if(TARGET ${QBMMIA_UT_KERNEL_OBJ_TARGET})
        add_dependencies(${QBMMIA_UT_KERNEL_OBJ_TARGET} qbmmia_ut_cmct_block_patch)
    endif()
endif()
