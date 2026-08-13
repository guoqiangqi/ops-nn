# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
if((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    set(huber_loss_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/huber_loss_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/huber_loss_infershape.cpp
    )
    # dtype 宏名必须与 op_def 的输入/输出名一致（input/target/output）。
    #
    # soc 版本必须取 tikicpulib 支持列表中的名字：CANN 的
    # tools/tikicpulib/lib/cmake/tikicpulib-config.cmake 仅为 PRODUCT_TYPE_LIST_* 中列出的
    # product_type 创建 tikicpulib::<soc> 这个 ALIAS，其 V220 列表为
    #   ascend910B1;Ascend910B1;Ascend910B2;Ascend910B2C;Ascend910B3;Ascend910B4;...
    # 其中并不含小写的 "ascend910b"。此前写作小写导致 cmake 报
    #   Target "nn_op_kernel_ut_ascend910b" links to target "tikicpulib::ascend910b"
    #   but the target was not found
    # 本仓 experimental 下其他算子的取值统计：ascend910B1 共 64 处、Ascend910B3 共 1 处，
    # 故与主流保持一致取 ascend910B1（910B3 属同一 V220 系列，product_map 映射到同一实现库）。
    AddOpTestCase(huber_loss "ascend910B1"
                  "-DDTYPE_INPUT=float -DDTYPE_TARGET=float -DDTYPE_OUTPUT=float"
                  "${huber_loss_tiling_files}")
endif()
