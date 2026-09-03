# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# fused_conv2d is 5102-only: op_host/fused_conv2d_def.cpp registers a single
# AICore config and the kernel's geometry (fused_conv2d_geometry.h) is sized
# against the 5102's L1/L0. So exactly one soc here.
#
# NOTE on the soc list: AddOpTestCase splits supportedSocVersion on the CMake
# list separator, i.e. a SEMICOLON. Writing "MC62CM12AA <other>" with a space
# produces one bogus token that matches nothing and silently disables every soc
# -- if a second soc is ever added here it must be "MC62CM12AA;<other>".
#
# The third argument is the extra-compile-options string. This kernel takes no
# DTYPE_* macros -- fused_conv2d.cpp is fixed at int8 in / int32 accumulate /
# int8 out, because the 5102 cube has no floating-point accumulator -- so there
# is nothing real to pass; -DFUSED_CONV2D_UT=1 is a harmless non-empty marker
# that also keeps the argument away from CMake's empty-argument edge cases.
#
# AddOpTestCase force-includes ${CMAKE_CURRENT_SOURCE_DIR}/fused_conv2d_tiling_def.h
# (it exists, so the generate-from-tiling-.so fallback is not used) and adds
# ${ASCEND_KERNEL_SRC_DST}/fused_conv2d as an include dir, which is how
# test_fused_conv2d.cpp can include "arch35/fused_conv2d_geometry.h" and
# static_assert the golden against the kernel's own geometry.
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    # UT 必须编 512 KB 那一档，出包用的是 1 MB 那一档。
    #
    # 为什么：CPU 仿真把 L1 截在 512 KB（kernel_utils_mode_cpu.h:283 对 3510||5102
    # 都是 1024*512），而这颗芯片真机是 1 MB（1952.ini.orig 的 l1_size=1048576）。
    # 默认几何按 1 MB 排（FC2D_L1_KB=1024, FC2D_HB=18，L1 用 958,464 B），在仿真里
    # 连 mid 那个 LocalTensor 都建不出来 —— CreateTensor 直接 abort：
    #     tensor size input is 265216, which should be in range (0, 262144]
    # 表现是每个核都挂掉、输出一个字节都没写，看起来像 kernel 彻底坏了。
    #
    # 512/6 那一档（L1 442,368 B）能装下。两档走的是同一条管道 —— 同一个 Dn2Nz、
    # 同一张 L1 地址表、同一条同步链、同一个 fixpipe 寻址 —— 只是 band 高度和分块
    # 表不同（分块表是从 MID_ROWS 自动推的，见 geometry.h 的 MakeTiles）。所以
    # UT 验的管道结论对两档都成立。
    #
    # 反过来说：这个 UT **不覆盖 1 MB 那一档的几何本身**。那一档的 L1 地址表由
    # geometry.h 的 static_assert 在编译期保证不重叠不越界，剩下的只能上板验。
    AddOpTestCase(fused_conv2d "MC62CM12AA" "-DFUSED_CONV2D_UT=1 -DFC2D_L1_KB=512 -DFC2D_HB=6")
endif()
