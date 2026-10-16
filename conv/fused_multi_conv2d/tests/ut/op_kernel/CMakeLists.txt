# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# fused_multi_conv2d is 5102-only: op_host/fused_multi_conv2d_def.cpp registers a single
# AICore config and op_kernel/arch35/*.h #error out on any other __NPU_ARCH__.
# So exactly one soc here.
#
# NOTE on the soc list: AddOpTestCase splits supportedSocVersion on the CMake
# list separator, i.e. a SEMICOLON. Writing "MC62CM12AA <other>" with a space
# produces one bogus token that matches nothing and silently disables every soc
# -- if a second soc is ever added here it must be "MC62CM12AA;<other>".
#
# AddOpTestCase force-includes ${CMAKE_CURRENT_SOURCE_DIR}/fused_multi_conv2d_tiling_def.h
# (it exists, so the generate-from-tiling-.so fallback is not used) and adds
# ${ASCEND_KERNEL_SRC_DST}/fused_multi_conv2d as an include dir, which is how the test
# can include "arch35/fused_multi_conv2d_impl.h".
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    # 不再需要 -DFC2D_L1_KB / -DFC2D_HB。
    #
    # 那两个宏是形状写死时期的产物：几何是编译期常量，而 CPU 仿真把 L1 截在
    # 512 KB（kernel_utils_mode_cpu.h:283 对 3510||5102 都是 1024*512），比真机的
    # 1 MB 紧一倍，所以 UT 必须编一档更小的 band 高度，否则 mid 那个 LocalTensor
    # 直接建不出来（CreateTensor abort），表现是每个核都挂掉、输出一个字节没写。
    #
    # 现在 band 高度是运行期的：UT 自己按 512 KB 的预算调 PickHb()（见
    # test_fused_multi_conv2d.cpp 的 L1_BUDGET_SIM），真机上 tiling 按平台报的 1 MB 调
    # 同一个函数。**两档走的是同一份代码**，不再需要靠宏分家。
    #
    # -DFUSED_MULTI_CONV2D_UT=1 留着只是个无害的非空标记，顺便避开 CMake 的空参数边界。
    AddOpTestCase(fused_multi_conv2d "MC62CM12AA" "-DFUSED_MULTI_CONV2D_UT=1")
endif()
