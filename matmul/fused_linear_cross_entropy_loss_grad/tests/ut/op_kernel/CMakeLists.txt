# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 使用AddOpTestCase
# param1：算子名称，以kernel方式命名
# param2：soc版本，多个以分号分隔，例如："ascend950pr_9599;AscendB1"
# param3：自定义编译选项，一般填写测试的一种典型数据类型组合，不需要则传入空字符串，例如："-DDTYPE_X=float"，多个使用空格分隔，例如："-DDTYPE_X=float -DDTYPE_Y=float"
# param4：该算子依赖的所有tiling源码文件
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(fused_linear_cross_entropy_loss_grad "ascend910B1" "")
endif()

# ── A5 arch35 kernel CPU 仿真 UT（迭代一新增）────────────────────────────────
# 不复用 AddOpTestCase：其用例 glob 会把根目录 A2/3 测试（extern "C" 符号）与 arch35 模板
# kernel 混链，且其 gen_tiling_head_file 生成链按 BEGIN_TILING_DATA_DEF 结构设计（本算子为
# plain struct，GET_TILING_DATA 由 UT 侧 flceg_tiling_def.h 提供——confusion_softmax_grad
# 950 UT 同款先例）。测试 TU 直接 #include 主线 kernel 源（qbmm_v3 arch35 UT 同款模式）。
# 接入方式：注册为 OPKERNEL_OBJECT_LIBS 全局对象 + 追加 fastOpTestSocVersions，由仓库标准
# per-soc UT 可执行 ops_nn_op_kernel_ut_ascend950pr_9599 统一构建/运行（ENABLE_UT_EXEC 时
# 构建后自动执行）。仅 ascend950 UT 构建接入（910b/910_93 构建零影响）；需 CANN 提供 950
# CPU 仿真（tikicpulib::ascend950pr_9599：本地 CANN 9.1.0 与容器 CANN 9.0.1 均实测可运行；
# 若目标 CANN 缺该 sim 库则自动跳过）。
#
# ── 迭代二 TPL 全 KEY 扩展（8/8 TilingKey 实例化编译+运行）───────────────────
# per-bin 多 TU（仿设备构建链 asc_opc 按 binary.json 下发宏）：一个 TU 一组
# DTYPE_INPUT/DTYPE_MASKED_TARGET 宏，模板组合互斥瓜分 8 组 KEY（ODR 纪律，见
# flceg_ut_tpl_common.h 文件头）：
#   主线 TU（fp16/int64）→ KEY=0/4；int32 TU → KEY=1/5；bf16 TU → KEY=2/6；bf16-int32 TU → KEY=3/7
if (UT_TEST_ALL OR OP_KERNEL_UT)
    list(FIND ASCEND_COMPUTE_UNIT "ascend950" FLCEG_950_UNIT_IDX)
    if (FLCEG_950_UNIT_IDX GREATER_EQUAL 0 AND TARGET tikicpulib::ascend950pr_9599)
        add_library(opkernel_flceg_arch35_ut OBJECT
            ${CMAKE_CURRENT_SOURCE_DIR}/arch35/test_fused_linear_cross_entropy_loss_grad.cpp)
        target_include_directories(opkernel_flceg_arch35_ut PRIVATE
            ${ASCEND_DIR}/${SYSTEM_PREFIX}/asc/include
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_kernel/arch35
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_kernel
            ${CMAKE_CURRENT_SOURCE_DIR}/arch35
        )
        target_compile_options(opkernel_flceg_arch35_ut PRIVATE
            -include ${CMAKE_CURRENT_SOURCE_DIR}/arch35/flceg_tiling_def.h
        )
        target_compile_definitions(opkernel_flceg_arch35_ut PRIVATE
            DTYPE_INPUT=half
            DTYPE_MASKED_TARGET=int64_t
        )
        # OBJECT 库经链接获取 tikicpulib 的接口 include/defines（3510 CPU 仿真编译环境）
        # 与仓库 gtest 头文件路径（ut.cmake 对 opkernel 对象库同款做法）
        target_link_libraries(opkernel_flceg_arch35_ut PRIVATE
            tikicpulib::ascend950pr_9599
            gtest
        )
        set_property(GLOBAL APPEND PROPERTY OPKERNEL_OBJECT_LIBS opkernel_flceg_arch35_ut)

        # 迭代二：per-bin 非主线 KEY TU（KEY=1/5 fp16-int32、KEY=2/6 bf16-int64、KEY=3/7 bf16-int32）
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
                ${CMAKE_CURRENT_SOURCE_DIR}/arch35/test_fused_linear_cross_entropy_loss_grad_${FLCEG_BIN_SUFFIX}.cpp)
            target_include_directories(opkernel_flceg_arch35_ut_${FLCEG_BIN_SUFFIX} PRIVATE
                ${ASCEND_DIR}/${SYSTEM_PREFIX}/asc/include
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_kernel/arch35
                ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_kernel
                ${CMAKE_CURRENT_SOURCE_DIR}/arch35
            )
            target_compile_options(opkernel_flceg_arch35_ut_${FLCEG_BIN_SUFFIX} PRIVATE
                -include ${CMAKE_CURRENT_SOURCE_DIR}/arch35/flceg_tiling_def.h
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

        list(FIND fastOpTestSocVersions "ascend950pr_9599" FLCEG_950_SOC_IDX)
        if (FLCEG_950_SOC_IDX EQUAL -1)
            set(fastOpTestSocVersions ${fastOpTestSocVersions} ascend950pr_9599
                CACHE STRING "fastOp Test SocVersions" FORCE)
        endif()
    else()
        message(STATUS "flceg arch35 kernel ut skipped: require ascend950 compute unit + tikicpulib::ascend950pr_9599 cpu sim lib")
    endif()
endif()