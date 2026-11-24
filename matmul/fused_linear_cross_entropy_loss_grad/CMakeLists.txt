# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software and can be redistributed it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# Host sources with per-soc tiling dir pairing: "root" = legacy op_host/ root for
# A2/A3 (dir itself is globbed by default), "arch35" = isolated A5 tiling dir.
# UT side follows the same pairing via add_all_ut_sources.
# DEPENDENCIES must stay last (dependency_parser.py KEYS whitelist ordering).
set(SUPPORT_COMPUTE_UNIT "ascend910b" "ascend910_93" "ascend950")
set(SUPPORT_TILING_DIR "root" "root" "arch35")
add_all_modules_sources(
    ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
    TILING_DIR ${SUPPORT_TILING_DIR}
    DEPENDENCIES mat_mul_v3
)

# Kernel sources: A2/A3 use default root sources (defaults kept identical to the
# legacy build, verified by binary diff); A5 uses the isolated arch35/ source.
# SIMPLIFIED_KEY/AUTO_SYNC left at defaults (verified on device, see commit message).
add_kernel_sources(
    COMPUTE_UNITS ascend910b ascend910_93
)

add_kernel_sources(
    KERNEL_SRC arch35/fused_linear_cross_entropy_loss_grad.cpp
    COMPUTE_UNITS ascend950
)

# A2/A3 kernel CPU-sim UT (standard path; the 950 UT is registered separately below).
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(
        "ascend910B1"
        ""
    )
endif()

# A5 arch35 kernel UT: four per-bin object libs split the 8 TilingKey combos via
# DTYPE_INPUT/DTYPE_MASKED_TARGET macros (main TU fp16/int64 -> KEY=0/4; int32,
# bf16, bf16-int32 TUs -> KEY=1/5, 2/6, 3/7). Registered as OPKERNEL_OBJECT_LIBS
# objects consumed by the standard per-soc UT executable.
# Not via AddOpTestCase: its glob would mix root A2/A3 tests with the arch35
# template kernel, and its gen_tiling_head_file assumes BEGIN_TILING_DATA_DEF
# while this op uses a plain struct (UT-side flceg_tiling_def.h instead).
if (UT_TEST_ALL OR OP_KERNEL_UT)
    list(FIND ASCEND_COMPUTE_UNIT "ascend950" FLCEG_950_UNIT_IDX)
    if (FLCEG_950_UNIT_IDX GREATER_EQUAL 0 AND TARGET tikicpulib::ascend950pr_9599)
        set(FLCEG_UT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/tests/ut/op_kernel)
        add_library(opkernel_flceg_arch35_ut OBJECT
            ${FLCEG_UT_DIR}/arch35/test_fused_linear_cross_entropy_loss_grad.cpp)
        target_include_directories(opkernel_flceg_arch35_ut PRIVATE
            ${ASCEND_DIR}/${SYSTEM_PREFIX}/asc/include
            ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/arch35
            ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
            ${FLCEG_UT_DIR}/arch35
        )
        target_compile_options(opkernel_flceg_arch35_ut PRIVATE
            -include ${FLCEG_UT_DIR}/arch35/flceg_tiling_def.h
        )
        target_compile_definitions(opkernel_flceg_arch35_ut PRIVATE
            DTYPE_INPUT=half
            DTYPE_MASKED_TARGET=int64_t
        )
        # OBJECT lib obtains the 3510 CPU-sim compile environment and repo gtest
        # headers through linking (same approach as ut.cmake for opkernel objects).
        target_link_libraries(opkernel_flceg_arch35_ut PRIVATE
            tikicpulib::ascend950pr_9599
            gtest
        )
        set_property(GLOBAL APPEND PROPERTY OPKERNEL_OBJECT_LIBS opkernel_flceg_arch35_ut)

        # Per-bin TUs for the non-mainline KEYs (KEY=1/5, 2/6, 3/7).
        set(FLCEG_TPL_UT_SUFFIXES tpl_int32 tpl_bf16 tpl_bf16_int32)
        set(FLCEG_TPL_UT_INS half bfloat16_t bfloat16_t)
        set(FLCEG_TPL_UT_IDXS int32_t int64_t int32_t)
        list(LENGTH FLCEG_TPL_UT_SUFFIXES FLCEG_TPL_UT_CNT)
        math(EXPR FLCEG_TPL_UT_LAST "${FLCEG_TPL_UT_CNT} - 1")
        foreach(FLCEG_I RANGE ${FLCEG_TPL_UT_LAST})
            list(GET FLCEG_TPL_UT_SUFFIXES ${FLCEG_I} FLCEG_BIN_SUFFIX)
            list(GET FLCEG_TPL_UT_INS ${FLCEG_I} FLCEG_BIN_IN)
            list(GET FLCEG_TPL_UT_IDXS ${FLCEG_I} FLCEG_BIN_IDX)
            add_library(opkernel_flceg_arch35_ut_${FLCEG_BIN_SUFFIX} OBJECT
                ${FLCEG_UT_DIR}/arch35/test_fused_linear_cross_entropy_loss_grad_${FLCEG_BIN_SUFFIX}.cpp)
            target_include_directories(opkernel_flceg_arch35_ut_${FLCEG_BIN_SUFFIX} PRIVATE
                ${ASCEND_DIR}/${SYSTEM_PREFIX}/asc/include
                ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/arch35
                ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
                ${FLCEG_UT_DIR}/arch35
            )
            target_compile_options(opkernel_flceg_arch35_ut_${FLCEG_BIN_SUFFIX} PRIVATE
                -include ${FLCEG_UT_DIR}/arch35/flceg_tiling_def.h
            )
            target_compile_definitions(opkernel_flceg_arch35_ut_${FLCEG_BIN_SUFFIX} PRIVATE
                DTYPE_INPUT=${FLCEG_BIN_IN}
                DTYPE_MASKED_TARGET=${FLCEG_BIN_IDX}
            )
            target_link_libraries(opkernel_flceg_arch35_ut_${FLCEG_BIN_SUFFIX} PRIVATE
                tikicpulib::ascend950pr_9599
                gtest
            )
            set_property(GLOBAL APPEND PROPERTY OPKERNEL_OBJECT_LIBS
                opkernel_flceg_arch35_ut_${FLCEG_BIN_SUFFIX})
        endforeach()
        unset(FLCEG_BIN_SUFFIX)
        unset(FLCEG_BIN_IN)
        unset(FLCEG_BIN_IDX)
        unset(FLCEG_I)
        unset(FLCEG_TPL_UT_LAST)
        unset(FLCEG_TPL_UT_CNT)
        unset(FLCEG_UT_DIR)

        list(FIND fastOpTestSocVersions "ascend950pr_9599" FLCEG_950_SOC_IDX)
        if (FLCEG_950_SOC_IDX EQUAL -1)
            set(fastOpTestSocVersions ${fastOpTestSocVersions} ascend950pr_9599
                CACHE STRING "fastOp Test SocVersions" FORCE)
        endif()
    else()
        message(STATUS "flceg arch35 kernel ut skipped: require ascend950 compute unit + tikicpulib::ascend950pr_9599 cpu sim lib")
    endif()
endif()
