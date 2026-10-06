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
    # 将 AddOpTestCase 的 kernel TU 槽位重定向到 UT TU（grouped_situ_mx_quant_ut.cpp）：
    # 本算子 kernel 为 arch35 RegBase 实现，CPU 仿真环境无法链接/执行 Reg 指令，真实
    # kernel 源由 UT TU 原样 #include 纳入并替换 VF 分发点为标量等价实现（仓内先例：
    # loss/sigmoid_focal_loss_grad 的 UT 做法）。效果等价 add_kernel_sources(KERNEL_SRC
    # ...)，但该宏按目录名推导算子名，无法在 tests/ut/op_kernel 上下文使用，故直接
    # 维护 kernel_src_list（仅 AddOpTestCase 的 kernel TU 解析读取；--pkg 构建不处理
    # tests 目录，不受影响）。
    set(GROUPED_SITU_MX_QUANT_UT_KERNEL_ENTRY "GroupedSituMxQuant ascend950 grouped_situ_mx_quant_ut")
    if(EXISTS "${CMAKE_BINARY_DIR}/CMakeCache.txt")
        file(READ "${CMAKE_BINARY_DIR}/CMakeCache.txt" _grouped_situ_mx_quant_cache_content)
        if(NOT _grouped_situ_mx_quant_cache_content MATCHES "grouped_situ_mx_quant_ut")
            file(APPEND "${CMAKE_BINARY_DIR}/CMakeCache.txt"
                "kernel_src_list:INTERNAL=${GROUPED_SITU_MX_QUANT_UT_KERNEL_ENTRY}\n")
        endif()
        unset(_grouped_situ_mx_quant_cache_content)
    endif()
    set(kernel_src_list "${kernel_src_list};${GROUPED_SITU_MX_QUANT_UT_KERNEL_ENTRY}"
        CACHE INTERNAL "kernel source" FORCE)
    unset(GROUPED_SITU_MX_QUANT_UT_KERNEL_ENTRY)

    AddOpTestCase(grouped_situ_mx_quant "ascend950pr_9599" "")

    # UT TU 不属于 op_kernel/，由 kernel_src_copy 之外补充拷贝到 kernel 源目录
    # （AddOpTestCase 从 ASCEND_KERNEL_SRC_DST/<op>/ 解析 kernel TU 文件）。
    add_custom_target(grouped_situ_mx_quant_ut_src_copy
        COMMAND ${CMAKE_COMMAND} -E make_directory ${ASCEND_KERNEL_SRC_DST}/grouped_situ_mx_quant
        COMMAND cp -f ${CMAKE_CURRENT_SOURCE_DIR}/grouped_situ_mx_quant_ut.cpp
                ${ASCEND_KERNEL_SRC_DST}/grouped_situ_mx_quant/
        VERBATIM
    )
    if(TARGET ascendc_kernel_ut_src_copy_grouped_situ_mx_quant)
        add_dependencies(ascendc_kernel_ut_src_copy_grouped_situ_mx_quant grouped_situ_mx_quant_ut_src_copy)
    endif()
endif()
