# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 这个算子只注册了 mc62 一个配置，几何也只按 5102 的 UB 标定，所以这里只有一个 soc。
#
# 注意 soc 列表的分隔符：AddOpTestCase 按 **CMake 的列表分隔符（分号）** 切
# supportedSocVersion。写成 "MC62CM12AA <other>" 用空格分隔会得到一个谁也匹配不上的
# 畸形 token，结果是**静默禁掉所有 soc**。将来真要加第二个 soc，必须写
# "MC62CM12AA;<other>"。
#
# 第三个参数是额外编译选项。本 kernel 不吃任何 DTYPE_* 宏（这一版写死 fp32），
# -DDEC_ENC_FUSED_KERNEL_UT=1 只是个无害的非空标记，同时避开 CMake 空参数的边界情况。
#
# AddOpTestCase 会强制包含 ${CMAKE_CURRENT_SOURCE_DIR}/dec_enc_fused_kernel_tiling_def.h
# （它存在，所以不走"从 tiling .so 生成"那条回退），并把 kernel 源目录加进 include
# 路径 —— 这就是 test_dec_enc_fused_kernel.cpp 能直接 include
# "arch35/dec_enc_fused_kernel_impl.h" 的原因。
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(dec_enc_fused_kernel "MC62CM12AA" "-DDEC_ENC_FUSED_KERNEL_UT=1")
endif()
