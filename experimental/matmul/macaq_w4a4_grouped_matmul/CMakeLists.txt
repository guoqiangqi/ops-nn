# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
add_sources()

# GCC 7 exposes unsupported __float128 overloads to CCE in GNU dialects.
# Keep the shared extension configuration unchanged and use ISO C++17 here.
set_target_properties(${TARGET_NAME} PROPERTIES CXX_EXTENSIONS OFF)

# 本算子仅支持 A5（DAV_3510）。默认构建不带 PE_COMPILE_ARGS，落到 dav-2201，
# 此时不定义该宏，kernel 整体不参与编译，算子仍注册但调用时报错。
#
# 这里不在源码里直接判断 __NPU_ARCH__：add_sources() 用一次编译命令把同一个 TU
# 编译三遍（cube、vector、host），其中只有两个 device pass 定义 __NPU_ARCH__，
# 而 torch 入口在 host pass 上，用 __NPU_ARCH__ 判断会把 A5 上的算子也一并关掉。
# PE_COMPILE_ARGS 对三个 pass 是一致的，故由 CMake 统一下发。
if("$ENV{PE_COMPILE_ARGS}" MATCHES "dav-3510")
    target_compile_definitions(${TARGET_NAME} PRIVATE MACAQ_W4A4_A5=1)
endif()
