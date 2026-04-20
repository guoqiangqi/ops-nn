# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if (UT_TEST_ALL OR OP_KERNEL_UT)
    # 1. 收集算子依赖的 Host 侧文件 (Tiling 和 Infershape 逻辑)
    # 因为 Kernel 在模拟执行时，需要调用 Host 的代码来生成 TilingData
    # 断点测试  ---message(FATAL_ERROR "【断点检查】我进到 rsqrt_grad 的 UT CMake 里了！")
    set(rsqrt_grad_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/rsqrt_grad_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/rsqrt_grad_infershape.cpp
    )

    # 2. 调用核心宏，将 Kernel 测试用例加入编译树
    # param1: 算子名称 (必须是小写的 kernel 命名格式)
    # param2: 支持的芯片型号 (如 Ascend910A, Ascend910B 等，请根据你的实际环境填写)
    # param3: 预编译宏选项 (如果你的算子使用了宏控制类型，需要传；否则留空 "")
    # param4: 刚刚收集的依赖文件
    AddOpTestCase(rsqrt_grad "ascend910b" "-DDTYPE_Y=float -DDTYPE_GRAD_Y=float -DDTYPE_GRAD_X=float" "${rsqrt_grad_tiling_files}")    
endif()