# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    # 算子自己的tiling文件路径
    set(scatter_update_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/scatter_update_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/scatter_update_infershape.cpp
        )
    # 使用AddOpTestCase
    # param1：算子名称，以kernel方式命名
    # param2：soc版本，多个以分号分隔。
    #   UT 运行环境为 910B 仿真器（仓内 kernel UT 框架的受支持目标），310B 以门禁编译为准：
    #   本 PR 目标是让 ScatterUpdate 在 310B 上可编译、可运行，仿真正确性验证在 910B 仿真器完成。
    # param3：自定义编译选项，典型数据类型组合
    # param4：该算子依赖的所有tiling源码文件
    AddOpTestCase(scatter_update "ascend910B1" "-DDTYPE_DATA=float -DDTYPE_INDICES=int64_t"
                  "${scatter_update_tiling_files}")
endif()
