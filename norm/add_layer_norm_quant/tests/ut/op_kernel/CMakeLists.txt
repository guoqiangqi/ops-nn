# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License")
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(add_layer_norm_quant "ascend910B1" "" )
    AddOpTestCase(add_layer_norm_quant "ascend950pr_9599" "" MULTI_KERNEL_TARGET add_layer_norm norm_common)
    if(("ascend950" IN_LIST ASCEND_COMPUTE_UNIT OR "ascend950pr_9599" IN_LIST ASCEND_COMPUTE_UNIT)
        AND TARGET ascendc_kernel_ut_src_copy_add_layer_norm_quant)
        if(NOT TARGET add_layer_norm_quant_950_dependency_src_copy)
            kernel_src_copy(
                TARGET add_layer_norm_quant_950_dependency_src_copy
                IMPL_DIR ${PROJECT_SOURCE_DIR}/norm/add_layer_norm
                DST_DIR ${ASCEND_KERNEL_SRC_DST}
            )
        endif()
        add_dependencies(ascendc_kernel_ut_src_copy_add_layer_norm_quant
            add_layer_norm_quant_950_dependency_src_copy)
        if(NOT TARGET norm_common_ut_src_copy)
            add_custom_target(norm_common_ut_src_copy
                COMMAND ${CMAKE_COMMAND} -E copy_directory
                    ${PROJECT_SOURCE_DIR}/norm/norm_common/op_kernel
                    ${CMAKE_BINARY_DIR}/tbe/ascendc/norm_common
            )
        endif()
        add_dependencies(ascendc_kernel_ut_src_copy_add_layer_norm_quant norm_common_ut_src_copy)
    endif()
endif()
