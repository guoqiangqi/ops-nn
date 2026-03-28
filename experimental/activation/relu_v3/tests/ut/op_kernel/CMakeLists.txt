# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    set(relu_v3_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/relu_v3_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/relu_v3_infershape.cpp
    )
    AddOpTestCase(relu_v3 "ascend910B1" "-DDTYPE_X=float" "${relu_v3_tiling_files}")

    # 其它 DTYPE_X 各一个 OBJECT 库链入 nn_op_kernel_ut_*。源文件不得命名为 test_relu_v3*.cpp，
    # 否则会被 AddOpTestCase 的 file(GLOB test_relu_v3*.cpp) 一并编入 opkernel_relu_v3（仅 -DDTYPE_X=float）。
    if(TARGET opkernel_relu_v3)
        macro(relu_v3_add_icpu_dtype_object _suffix _dtype_macro)
            set(_relu_icpu_tgt opkernel_relu_v3_${_suffix})
            add_library(${_relu_icpu_tgt} OBJECT
                ${CMAKE_CURRENT_SOURCE_DIR}/relu_v3_icpu_ut_${_suffix}.cpp
            )
            add_dependencies(${_relu_icpu_tgt} opkernel_relu_v3)
            # 与 AddOpTestCase 生成的 relu_v3_tiling_data.h 一致，提供 GET_TILING_DATA_WITH_STRUCT /
            # REGISTER_TILING_DEFAULT 等 ICPU 宏（否则仅 DTYPE_X 不同时编译 relu_v3.cpp 会报宏未定义）。
            target_compile_options(${_relu_icpu_tgt} PRIVATE
                -g
                -include "${CMAKE_CURRENT_BINARY_DIR}/relu_v3_tiling_data.h"
                "-DDTYPE_X=${_dtype_macro}"
                -DUT_SOC_VERSION="Ascend910B1"
                -DKERNELUT=1
            )
            target_link_libraries(${_relu_icpu_tgt} PRIVATE
                $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
                tikicpulib::ascend910B1
                gtest
            )
            target_include_directories(${_relu_icpu_tgt} PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}
                ${ASCEND_DIR}/include/base/context_builder
                ${PROJECT_SOURCE_DIR}/tests/ut/op_kernel
                ${PROJECT_SOURCE_DIR}/tests/ut/common
                ${PROJECT_SOURCE_DIR}/conv/conv3d_backprop_input_v2/op_kernel
                ${ASCEND_KERNEL_SRC_DST}/relu_v3
                ${CMAKE_BINARY_DIR}/tbe/ascendc/
                ${CMAKE_BINARY_DIR}/tbe/ascendc/common
                ${OPBASE_INC_DIRS}
            )
            set_property(GLOBAL APPEND PROPERTY OPKERNEL_OBJECT_LIBS ${_relu_icpu_tgt})
        endmacro()

        relu_v3_add_icpu_dtype_object(half half)
        relu_v3_add_icpu_dtype_object(bf16 bfloat16_t)
        relu_v3_add_icpu_dtype_object(int8 int8_t)
        relu_v3_add_icpu_dtype_object(uint8 uint8_t)
        relu_v3_add_icpu_dtype_object(int32 int32_t)
    endif()
endif()
