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
# list separator, i.e. a SEMICOLON. Writing "ascend950pr_9599 MC62CM12AA" with a
# space produces one bogus token that matches nothing and silently disables
# every soc -- if a second soc is ever added here it must be
# "MC62CM12AA;<other>".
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
    AddOpTestCase(fused_conv2d "MC62CM12AA" "-DFUSED_CONV2D_UT=1")
endif()
