# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software and can be redistributed and/or modified it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# ── host 源接入（A5 物理隔离，COMPUTE_UNIT/TILING_DIR 一一配对）──────────────────
# ascend910b/ascend910_93（同属 dav_2201）→ "root"（占位：op_host/root/ 目录不存在，
#   glob 结果为空；A2/3 tiling 源位于 op_host 根目录，由 add_tiling_sources 的根目录
#   glob 始终收集，与旧 op_host/CMakeLists.txt 行为严格一致）；
# ascend950（dav_3510）→ arch35（950 构建额外收集 op_host/arch35/ tiling 源；UT 侧
#   add_all_ut_sources 同规则，仅 950 构建接入 tests/ut/op_host/arch35/ 用例）。
# DEPENDENCIES 置于参数末尾（scripts/util/dependency_parser.py 按 KEYS 白名单解析
# ops_config.txt；COMPUTE_UNIT/TILING_DIR 均在白名单内，其后的未知名才会被当作依赖算子）。
set(SUPPORT_COMPUTE_UNIT "ascend910b" "ascend910_93" "ascend950")
set(SUPPORT_TILING_DIR "root" "root" "arch35")
add_all_modules_sources(
    ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
    TILING_DIR ${SUPPORT_TILING_DIR}
    DEPENDENCIES mat_mul_v3
)

# ── kernel 源分发（自 op_kernel/CMakeLists.txt 移植，A5 物理隔离）─────────────────
# 块1：910b/910_93 → 根目录默认源（缺省 KERNEL_SRC=算子名；与旧体系严格一致，
#       A2/3 隔离回归以双 soc binary diff 为空验收）；
# 块2：ascend950 → arch35 隔离源（替换 upstream 共享文件原地扩展的 950 路径）。
#
# 【P-1/P-3 POC 实测定稿】：
#   - SIMPLIFIED_KEY 取缺省 "0"——None 会使本算子被排除出 binary_info_config.json
#     （gen_binary_info_config.py del_null_simply_key_op 分支），运行时报 561112 "does not has any
#     binary"；950 运行时支持 mode 0 签名匹配（built-in 596 算子同模式），本算子单 kernel per 签名，
#     无需 diy 多 kernel 键（tbmm/gemm_v3 用 None+diy 因其多 kernel 变体）。
#     注：upstream 旧注册为 SIMPLIFIED_KEY 1；本方 binary.json 无 simplified_key 字段（缺省 "0"），
#     以本方 NPU 实测口径为准，故不声明该参数。
#   - AUTO_SYNC/OPTIONS 取缺省（--cce-auto-sync 使能）——"950 MIX + AUTO_SYNC false" 为仓内无先例
#     组合（950 既有 AUTO_SYNC false 先例均为 AIC_ONLY），实测该组合下 AIV 分区不执行（U 未写入、
#     BT=0 weightGradOut 未清零、GEMM 消费脏内存导致输出非确定）。950 MIX 先例（conv3d_v2/
#     conv3d_transpose_v2，无 add_kernel_sources 定制 → 默认 auto-sync + 显式 CrossCore/SyncAll）
#     与本算子段间 SyncAll<false> 显式同步方式一致，回归默认选项。
add_kernel_sources(
    COMPUTE_UNITS ascend910b ascend910_93
)

add_kernel_sources(
    KERNEL_SRC arch35/fused_linear_cross_entropy_loss_grad.cpp
    COMPUTE_UNITS ascend950
)

# ── A2/3 kernel CPU 仿真 UT（标准 AddOpTestCase 路径）─────────────────────────────
# param1：soc版本，多个以分号分隔，例如："ascend910B1;Ascend9109391"
# param2：自定义编译选项，一般填写测试的一种典型数据类型组合，不需要则传入空字符串
# 注：仅注册 ascend910B1——950（arch35）kernel UT 不走标准 glob（会把根目录 A2/3 测试与
# arch35 模板 kernel 混链），由下方专用对象库注册承接。
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(
        "ascend910B1"
        ""
    )
endif()

# ── A5 arch35 kernel CPU 仿真 UT（自 tests/ut/op_kernel/CMakeLists.txt 移植）───────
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
# ── 迭代二 TPL 全 KEY 扩展（8/8 TilingKey 实例化编译+运行）────────────────────────
# per-bin 多 TU（仿设备构建链 asc_opc 按 binary.json 下发宏）：一个 TU 一组
# DTYPE_INPUT/DTYPE_MASKED_TARGET 宏，模板组合互斥瓜分 8 组 KEY（ODR 纪律，见
# flceg_ut_tpl_common.h 文件头）：
#   主线 TU（fp16/int64）→ KEY=0/4；int32 TU → KEY=1/5；bf16 TU → KEY=2/6；bf16-int32 TU → KEY=3/7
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
